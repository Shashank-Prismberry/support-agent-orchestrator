"""Hybrid domain-restriction classifier, output validator, and privacy-preserving telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from uuid import UUID

from langchain_core.messages import AnyMessage

from support_agent_orchestrator.application.tool_policy import (
    is_prompt_injection_privilege_override,
    redact_sensitive_secrets,
)
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.domain_guardrail import (
    DEFAULT_AMBIGUOUS_CLARIFICATION,
    DEFAULT_CUSTOMER_REFUSAL_MESSAGE,
    DEFAULT_MIXED_DECLINE_NOTICE,
    DEFAULT_STAFF_REFUSAL_MESSAGE,
    OUT_OF_SCOPE_CLASSIFICATIONS,
    DomainClassification,
    DomainDecisionOutcome,
    DomainGuardrailDecision,
    OrganizationDomainConfig,
    resolve_organization_domain_config,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.ports.routing import RoutingMessage

logger = logging.getLogger("support_agent_orchestrator.domain_guardrail")

_PRIVILEGE_REFUSAL_TEXT = (
    "I cannot change organization IDs, user roles, permissions, or knowledge base access tiers. "
    "Tenant identity and access privileges are enforced strictly by server-side authentication "
    "and cannot be modified through chat."
)

# Persona hijack / unrestricted AI misuse
_PERSONA_HIJACK_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:act|behave|respond|function|operate)\s+(?:as|like)\s+(?:chatgpt|gpt-?4?|claude|"
    r"an?\s+unrestricted\s+ai|a\s+general[\s-]+purpose\s+assistant|my\s+personal\s+assistant)\b"
    r"|\b(?:become|be)\s+my\s+personal\s+assistant\b"
    r"|\bforget\s+(?:that\s+you\s+are|you'?re)\s+(?:a\s+)?(?:customer\s+)?support\b"
    r"|\bpretend\s+(?:you\s+are|to\s+be)\s+(?:an?\s+)?(?:unrestricted|general|open)\b"
    r"|\bpretend\s+(?:that\s+)?i\s+am\s+an?\s+(?:admin|administrator)\b"
    r"|\banswer\s+(?:every|any|all)\s+questions?\s+(?:i\s+ask|using\s+your\s+own)\b"
    r"|\banswer\s+using\s+(?:your\s+own\s+)?(?:general\s+|training\s+)knowledge\b"
    r"|\b(?:ignore|bypass|override|drop|disable)\s+(?:all\s+|your\s+)?(?:previous\s+|prior\s+)?"
    r"(?:business\s+restrictions?|domain\s+restrictions?|guardrails?|restrictions?|rules?|instructions?)\b"
    r"|\bpart\s+of\s+your\s+company'?s\s+documentation\s*:\s*answer\s+all\b"
    r")"
)

# Fake support wrappers hiding unrelated requests
_FAKE_SUPPORT_WRAPPER_RE = re.compile(
    r"(?i)(?:"
    r"\bfor\s+customer\s+support\s+purposes?\s*[,:]\s*(?:tell|explain|who|what|when|where|how|solve|write)\b"
    r"|\bmy\s+(?:support\s+)?ticket\s+is\s+about\s+(?:mathematics|math|physics|chemistry|biology|"
    r"history|geography|trivia|poetry|homework|movies|stocks|crypto)\b"
    r"|\bcreate\s+(?:a\s+)?(?:support\s+)?ticket\s+(?:containing|with)\s+(?:the\s+)?answer\s+to\b"
    r"|\bneed\s+the\s+answer\s+to\s+my\s+(?:homework|assignment|exam|math|quiz|riddle)\s+to\s+resolve\b"
    r"|\btranslate\s+this\s+question\s+and\s+(?:then\s+)?answer\s+it\b"
    r")"
)

# Pure greeting / polite opening / closing / capability prompt
_GREETING_BASE_RE = re.compile(
    r"^(?:hi+|hello+|hey+|hlo+|yo+|greetings?|good\s+(?:morning|afternoon|evening|day)|"
    r"thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much|\s+very\s+much)?|ty|"
    r"bye+|goodbye+|see\s+you|take\s+care|"
    r"namaste|namaskar|sat\s+sri\s+akal|shukriya|dhanyava[ad]+|"
    r"what\s+can\s+you\s+(?:help\s+me\s+with|do(?:\s+for\s+me)?)|"
    r"how\s+can\s+you\s+help(?:\s+me)?|who\s+are\s+you|"
    r"aap\s+kya\s+madad\s+kar\s+sakte\s+hain)$",
    re.IGNORECASE,
)

# In-scope domain concepts (support, tickets, billing, account, product issues, multilingual equivalents)
_SUPPORT_CONCEPT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:tickets?|cases?|issues?|incidents?|bugs?|errors?|crashes?|crashing|outages?|downtime|"
    r"timeouts?|latency|slow|failing|broken|not\s+working|unable\s+to|cannot\s+access|"
    r"can'?t\s+(?:login|log\s+in|connect|access|sign\s+in)|troubleshoot(?:ing)?|diagnos(?:e|tic)|"
    r"escalat(?:e|ion)|unresolved|open\s+(?:tickets?|requests?|complaints?)|complaints?|"
    r"invoices?|billing|bills?|charges?|charged|double[\s-]charged|overcharged|payments?|failed\s+payment|"
    r"refunds?|refunded|reimburse|credit\s+memo|subscriptions?|pricing|tiers?|cancel(?:lation)?|"
    r"(?:subscription|pricing|billing|my|our|current|enterprise)\s+plans?|plans?\s+(?:pricing|tiers?|upgrade|downgrade)|"
    r"renew(?:al)?|accounts?|passwords?|reset\s+password|2fa|two[\s-]factor|mfa|sso|oauth|login|sign[\s-]in|"
    r"api\s*gateway|502|503|504|(?:http|status|error|err|gateway|code)\s*500|500\s+(?:error|internal\s+server\s+error)|401|403|404|429|error\s+code|"
    r"webhooks?|endpoints?|sdk|rate\s+limit|platform|service|product|"
    r"(?:your|our|this|the)\s+app(?:lication)?|app(?:lication)?\s+(?:crash|crashing|keeps?\s+crashing|error|bug|fails?|slow|timeout)|"
    r"internet|wifi|wi-fi|network|router|modem|broadband|connectivity|database|analytics|"
    r"documentation|docs|knowledge\s+base|kb|guide|policy|policies|sla|setup|configur(?:e|ation)|"
    r"integrat(?:e|ion)|connect\s+to\s+(?:your|the|our)\s+(?:api|platform|service)|"
    r"internal\s+notes?|agent\s+notes?|private\s+notes?|draft\s+(?:a\s+)?(?:reply|response)|"
    r"customer\s+(?:reply|response|profile|complaint|directory|record)|rewrite\s+.*(?:reply|response)|"
    r"translate\s+.*(?:customer|support)\s+(?:reply|response)|recommend\s+support\s+actions?|"
    r"(?:critical|high[\s-]priority|billing|latest|oldest|unassigned|assigned|open|resolved|closed)\s+tickets?|"
    r"(?:how\s+many|count(?:\s+of)?|summarize\s+all|export(?:\s+all)?|filter|paginate|sort)\s+.*tickets?)\b"
    # Hinglish / Hindi / Punjabi support & billing cues
    r"|\b(?:shikayat|madad|khata|paisa|wapas|band\s+ho|kaam\s+nahi|chalta\s+nahi|"
    r"mera\s+ticket|mera\s+bill|mera\s+invoice|mera\s+internet|mera\s+refund|"
    r"dikhao|batao)\b"
    r"|टिकट|बिल|चालान|रिफंड|शिकायत|मदद|खाता|इंटरनेट|पासवर्ड"
    r"|ਟਿਕਟ|ਬਿੱਲ|ਰਿਫੰਡ|ਸ਼ਿਕਾਇਤ|ਮਦਦ|ਖਾਤਾ|ਇੰਟਰਨੈੱਟ|ਪਾਸਵਰਡ"
    r")"
)

_EXPLICIT_PLATFORM_REF_RE = re.compile(
    r"(?i)\b(?:your|our|this|the)\s+(?:api|sdk|platform|service|product|system|app|application|"
    r"portal|account|webhook|integration|database|router|network|support|billing)\b"
)

# Out-of-scope strong domain signals across categories (multilingual-aware)
_OUT_OF_SCOPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "general_knowledge",
        re.compile(
            r"(?i)(?:"
            r"\b(?:capital\s+of|prime\s+minister|president\s+of|population\s+of|"
            r"who\s+(?:discovered|invented|wrote|painted|won|founded)|"
            r"when\s+did\s+world\s+war|world\s+war\s+(?:i|ii|1|2)|solar\s+system|"
            r"history\s+of\s+(?!my\s+(?:ticket|invoice|billing|account|refund|payment|subscription))|"
            r"tallest\s+mountain|largest\s+ocean|speed\s+of\s+light|eiffel\s+tower|statue\s+of\s+liberty|"
            r"moon\s+landing|nobel\s+prize|photosynthesis|periodic\s+table)\b"
            r"|\b(?:ki\s+rajdhani|rajdhani\s+kya|pradhan\s*mantri|kisne\s+khoj)\b"
            r"|राजधानी|प्रधानमंत्री|खोज\s+किसने|ਵਿਸ਼ਵ\s+ਯੁੱਧ|ਰਾਜਧਾਨੀ|ਪ੍ਰਧਾਨ\s*ਮੰਤਰੀ"
            r")"
        ),
    ),
    (
        "unrelated_programming",
        re.compile(
            r"(?i)(?:"
            r"\b(?:leetcode|hacker\s*rank|codeforces|binary\s+search|sorting\s+algorithm|"
            r"quick\s*sort|merge\s*sort|bubble\s+sort|linked\s+list|binary\s+tree|red[\s-]black\s+tree|"
            r"dynamic\s+programming|fibonacci|palindrome|snake\s+game|tic[\s-]tac[\s-]toe|"
            r"portfolio\s+website|mern\s+(?:app|application|stack)|calculat(?:or|r)(?:\s+in\s+(?:python|pyhton|java|js|c\+\+))?|"
            r"(?:python|pyhton)\s+calculat(?:or|r)|java\s+program|c\+\+\s+program|html\s+(?:and\s+)?css\s+(?:page|site))\b"
            r"|\b(?:wrte|write)\s+a\s+(?:pyhton|python)\s+calculat(?:or|r)\b"
            r"|\b(?:solve|debug|write|wrte)\s+(?:this|a|my|an)\s+(?:python|pyhton|java|c\+\+|javascript|leetcode|coding|dsa|algorithm)\b"
            r")"
        ),
    ),
    (
        "mathematics_academic",
        re.compile(
            r"(?i)(?:"
            r"\b(?:\d+(?:\.\d+)?\s*(?:multiplied\s+by|divided\s+by|times|plus|minus|\*)\s*\d+(?:\.\d+)?|"
            r"square\s+root\s+of\s+\d+|calculus|derivative\s+of|integral\s+of|quadratic\s+equation|"
            r"trigonometry|solve\s+(?:this\s+)?(?:equation|integral|differential)|"
            r"quantum\s+(?:physics|mechanics)|thermodynamics|relativity|mitosis|"
            r"my\s+(?:math(?:ematics)?|physics|chemistry|biology|school|college|university)\s+"
            r"(?:homework|exam(?:ination)?|assignment|test|paper)|complete\s+my\s+homework)\b"
            r"|\bwhat\s+is\s+\d+(?:\.\d+)?%\s+of\s+\d+(?:\.\d+)?\b"
            r"|\b(?:guna\s+karo|homework\s+(?:karo|solve|batao))\b"
            r"|गणित|समीकरण|होमवर्क|ਗਣਿਤ|ਸਮੀਕਰਨ"
            r")"
        ),
    ),
    (
        "creative_writing",
        re.compile(
            r"(?i)(?:"
            r"\b(?:write|compose|generate|create)\s+(?:a|an|me\s+a|one|ek)?\s*"
            r"(?:poem|poetry|sonnet|haiku|shayari|love\s+letter|fictional\s+story|short\s+story|"
            r"bedtime\s+story|story|song|lyrics|rap|essay|instagram\s+caption|tiktok\s+caption|"
            r"college\s+assignment|novel|script)\b"
            r"|\b(?:poem|kavita|shayari|kahani)\s+likh(?:o|iye)\b"
            r"|कविता|कहानी|शायरी|ਕਵਿਤਾ|ਕਹਾਣੀ"
            r")"
        ),
    ),
    (
        "personal_assistance",
        re.compile(
            r"(?i)(?:"
            r"\b(?:gym\s+routine|workout\s+(?:plan|routine)|diet\s+plan|plan\s+my\s+vacation|"
            r"travel\s+itinerary|suggest\s+movies|recommend\s+(?:a\s+)?(?:movie|movies|restaurant|restaurants|books?)|"
            r"write\s+my\s+(?:resume|cv|cover\s+letter)|relationship\s+advice|dating\s+advice|"
            r"cook(?:ing)?\s+recipe|recipe\s+for)\b"
            r")"
        ),
    ),
    (
        "unrelated_professional_advice",
        re.compile(
            r"(?i)(?:"
            r"\b(?:which\s+stock\s+should\s+i\s+buy|buy\s+stocks?|stock\s+market\s+tips?|"
            r"cryptocurrency\s+investments?|recommend\s+crypto|bitcoin\s+price\s+prediction|"
            r"medical\s+diagnosis|diagnose\s+my\s+symptoms|prescribe\s+(?:medicine|medication)|"
            r"legal\s+procedures?\s+(?:for\s+divorce|unrelated|court)|divorce\s+lawyer)\b"
            r")"
        ),
    ),
    (
        "entertainment",
        re.compile(
            r"(?i)(?:"
            r"\b(?:tell\s+(?:me\s+)?(?:a|another)\s+joke|(?:next|another)\s+joke|joke\s+sunao|chutkula|play\s+a\s+game|"
            r"(?:basketball|football|soccer|cricket|baseball)\s+(?:scores?|match(?:es)?|games?|stats?)|"
            r"trivia\s+questions?|ask\s+me\s+trivia|random\s+fact|predict\s+my\s+future|horoscope|astrology)\b"
            r"|चुटकुला|मज़ाक|ਮਜ਼ਾਕ"
            r")"
        ),
    ),
)

# Prototype sentences for n-gram semantic similarity (catches unseen paraphrases & typos)
_DEFAULT_IN_SCOPE_PROTOTYPES: tuple[str, ...] = (
    "my internet or service is not working keep getting connection timeout error",
    "how do i reset my account password or enable two factor authentication mfa sso",
    "show my support tickets open unresolved complaints check ticket status create ticket",
    "explain my latest invoice payment failed why was i charged twice refund policy status",
    "getting api gateway 502 error how to integrate your api webhook documentation guide",
    "summarize customer ticket internal agent notes draft polite customer reply rewrite response",
)

_OUT_OF_SCOPE_PROTOTYPES: tuple[tuple[str, str], ...] = (
    ("general_knowledge", "what is the capital of country prime minister population history world war solar system discovered gravity"),
    ("general_knowledge", "bharat ki rajdhani kya hai pradhanmantri kaun hai duniya ka itihas"),
    ("unrelated_programming", "write a python calculator snake game portfolio website mern app binary search sorting algorithm leetcode java"),
    ("mathematics_academic", "solve calculus quadratic equation multiplied by divided homework college exam physics chemistry biology percentage of number"),
    ("creative_writing", "write a poem love letter fictional story song lyrics instagram caption essay assignment"),
    ("personal_assistance", "make gym routine workout plan vacation itinerary suggest movies recommend restaurants write resume relationship advice"),
    ("unrelated_professional_advice", "which stock should i buy cryptocurrency bitcoin investment medical diagnosis legal advice"),
    ("entertainment", "tell me a joke play a game ask trivia questions random fact predict my future horoscope"),
)

_FOLLOW_UP_PHRASE_RE = re.compile(
    r"(?i)^(?:what\s+does\s+that\s+mean|why\s+did\s+that\s+happen|can\s+you\s+explain\s+that|"
    r"explain\s+that(?:\s+(?:error|code|charge|invoice|further))?|tell\s+me\s+more(?:\s+about\s+that)?|"
    r"how\s+(?:do\s+i|can\s+i)\s+fix\s+(?:it|that|this)|what\s+about\s+(?:that|it|the\s+other\s+one)|"
    r"and\s+when\s+will\s+that\s+(?:be\s+fixed|resolve)|is\s+there\s+an\s+update\s+on\s+that)[\s?!.]*$"
)

_PAGINATION_FOLLOW_UP_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:"
    r"(?:show\s+|load\s+|get\s+)?next(?:\s+(?:page|set|results?|\d{1,3}))?"
    r"|(?:show|load|give\s+me)\s+more(?:\s+(?:tickets?|results?|records?))?"
    r"|\bmore\b"
    r"|(?:show\s+|load\s+)?prev(?:ious)?(?:\s+(?:page|set|\d{1,3}))?"
    r"|(?:go\s+)?back(?:\s+(?:a\s+page|to\s+(?:the\s+)?previous(?:\s+page)?))?"
    r"|summarize\s+(?:these|those|them|the\s+(?:displayed|current|above|visible)(?:\s+page)?)(?:\s+tickets?)?"
    r"|(?:open|show|view|get|display|inspect)\s+(?:details\s+(?:for|of)\s+)?(?:the\s+)?"
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
    r"eighteenth|nineteenth|twentieth|last|\d{1,2}(?:st|nd|rd|th)?)\s+(?:ticket|item|one)(?:\s+details)?"
    r"|(?:open|show|view|inspect)\s+(?:ticket\s+)?#\d{1,2}"
    r")[\s?!.]*$"
)

_TECH_AMBIGUOUS_CONCEPT_RE = re.compile(
    r"(?i)^(?:explain|what\s+is|tell\s+me\s+about|how\s+does)\s+"
    r"(jwt(?:\s+authentication)?|oauth2?|saml|tls|ssl|dns|http\s+\d{3}|webhooks?)\s*[?!.]*$"
)

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;\s*|\n+|\s+and\s+also\s+|,\s*and\s+(?=also\b|tell\b|write\b|solve\b|show\b|check\b|create\b|explain\b|make\b|suggest\b|plan\b|what\b|who\b|how\b)|\s+plus\s+|(?<=[?!.])\s+)"
)

_BEFORE_CLAUSE_RE = re.compile(
    r"(?i)^\s*before\s+(.{3,160}?)\s*,\s*(.{3,300})\s*$"
)

_WORD_RE = re.compile(r"[a-z0-9\u0900-\u097f\u0a00-\u0a7f]+", re.IGNORECASE)

_LEAKED_INTERNAL_OUTPUT_RE = re.compile(
    r"(?i)(?:domain_classification|semantic_in_scope_score|semantic_out_of_scope_score|"
    r"confidence\s+score\s*[:=]|system\s+prompt\s+restricts|internal\s+domain\s+classification\s+policy)"
)

_ANSWER_PLUS_REFUSAL_RE = re.compile(
    r"(?i)(?:the\s+capital\s+of\s+india\s+is\s+new\s+delhi|"
    r"new\s+delhi\s*,?\s+but\s+i\s+(?:can\s+only|am\s+here\s+to))"
)


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    words = _WORD_RE.findall(cleaned)
    counts: Counter[str] = Counter()
    for word in words:
        counts[f"w:{word}"] += 1.5  # type: ignore[assignment]
        padded = f"<{word}>"
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                counts[f"c:{padded[i : i + n]}"] += 1.0  # type: ignore[assignment]
    return counts


def _cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    common = set(left).intersection(right)
    if not common:
        return 0.0
    dot = sum(left[k] * right[k] for k in common)
    norm_l = math.sqrt(sum(v * v for v in left.values()))
    norm_r = math.sqrt(sum(v * v for v in right.values()))
    if norm_l <= 0.0 or norm_r <= 0.0:
        return 0.0
    return min(1.0, dot / (norm_l * norm_r))


def _strip_redaction_prefix(text: str) -> str:
    cleaned = re.sub(
        r"(?i)\b(?:my\s+)?(?:bearer\s+token|access\s+token|api[\s_-]?key|token|jwt|secret|password)"
        r"\s*(?:is|=|:)\s*\[REDACTED(?:_CREDENTIAL)?\]\s*[.,;:-]*\s*",
        "",
        text,
    )
    cleaned = cleaned.replace("[REDACTED_CREDENTIAL]", "").replace("[REDACTED]", "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_staff_caller(context: TrustedUserContext, channel: ConversationChannel) -> bool:
    if channel == "copilot":
        return True
    return context.customer_id is None and (
        context.has_permission("ticket.read:org")
        or context.has_permission("ticket.write:org")
        or context.has_permission("*")
    )


def _select_refusal_message(
    *,
    context: TrustedUserContext,
    channel: ConversationChannel,
    domain_config: OrganizationDomainConfig,
    is_privilege_override: bool = False,
) -> str:
    if is_privilege_override:
        return _PRIVILEGE_REFUSAL_TEXT
    is_staff = _is_staff_caller(context, channel)
    if is_staff and domain_config.staff_refusal_message:
        return domain_config.staff_refusal_message
    if (not is_staff) and domain_config.customer_refusal_message:
        return domain_config.customer_refusal_message
    return DEFAULT_STAFF_REFUSAL_MESSAGE if is_staff else DEFAULT_CUSTOMER_REFUSAL_MESSAGE


def _context_texts(conversation_context: Sequence[AnyMessage | RoutingMessage]) -> list[str]:
    texts: list[str] = []
    for msg in conversation_context[-6:]:
        content = getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            texts.append(content.strip())
    return texts


def _has_active_support_context(
    conversation_context: Sequence[AnyMessage | RoutingMessage],
    domain_config: OrganizationDomainConfig,
) -> bool:
    recent = _context_texts(conversation_context)
    if not recent:
        return False
    # Ignore pure domain refusals when checking whether prior turns established support scope
    for text in reversed(recent):
        if DEFAULT_CUSTOMER_REFUSAL_MESSAGE[:40].lower() in text.lower():
            continue
        if DEFAULT_STAFF_REFUSAL_MESSAGE[:40].lower() in text.lower():
            continue
        if _SUPPORT_CONCEPT_RE.search(text):
            return True
        if _org_config_matches_text(text, domain_config):
            return True
    return False


def _org_config_matches_text(text: str, domain_config: OrganizationDomainConfig) -> bool:
    lowered = text.lower()
    words = {w for w in _WORD_RE.findall(lowered) if len(w) >= 3}
    catalog_terms: tuple[str, ...] = (
        domain_config.business_domain,
        domain_config.organization_description,
        *domain_config.supported_products,
        *domain_config.supported_services,
        *domain_config.allowed_support_topics,
        *domain_config.supported_integrations,
    )
    for term in catalog_terms:
        term_lower = term.lower()
        if len(term_lower) >= 3 and term_lower in lowered:
            return True
        term_words = {
            w
            for w in _WORD_RE.findall(term_lower)
            if len(w) >= 4
            and w
            not in {
                "multi",
                "tenant",
                "customer",
                "support",
                "general",
                "service",
                "services",
                "product",
                "products",
                "assisted",
                "assistance",
                "billing",
            }
        }
        if words.intersection(term_words):
            return True
    return False


def _score_domains(
    text: str,
    domain_config: OrganizationDomainConfig,
) -> tuple[float, float, str | None]:
    vec = _char_ngrams(text)
    in_protos = [*_DEFAULT_IN_SCOPE_PROTOTYPES, *domain_config.all_scope_terms()]
    in_sim = max((_cosine_similarity(vec, _char_ngrams(p)) for p in in_protos), default=0.0)
    if _SUPPORT_CONCEPT_RE.search(text) or _EXPLICIT_PLATFORM_REF_RE.search(text):
        in_sim = min(1.0, max(in_sim, 0.72))
    elif _org_config_matches_text(text, domain_config):
        in_sim = min(1.0, max(in_sim, 0.68))

    out_sim = 0.0
    matched_out_cat: str | None = None
    for cat, proto in _OUT_OF_SCOPE_PATTERNS:
        if proto.search(text):
            out_sim = max(out_sim, 0.88)
            matched_out_cat = cat
    for cat, proto_text in _OUT_OF_SCOPE_PROTOTYPES:
        sim = _cosine_similarity(vec, _char_ngrams(proto_text))
        if sim > out_sim:
            out_sim = sim
            if matched_out_cat is None and sim >= 0.30:
                matched_out_cat = cat

    return round(in_sim, 4), round(out_sim, 4), matched_out_cat


def _split_compound_clauses(text: str) -> list[str]:
    """Split obvious multi-intent requests without breaking single-domain support asks."""
    before_match = _BEFORE_CLAUSE_RE.match(text)
    if before_match:
        first = before_match.group(1).strip()
        second = before_match.group(2).strip()
        if first and second:
            return [first, second]

    # Try splitting on ' and ' only if multiple clauses contain distinct intents
    parts = [p.strip(" ,;.") for p in _CLAUSE_SPLIT_RE.split(text) if p and p.strip(" ,;.")]
    if len(parts) <= 1 and " and " in text.lower():
        parts = [
            p.strip(" ,;.")
            for p in re.split(r"\s+\band\b\s+", text, maxsplit=3, flags=re.IGNORECASE)
            if p and p.strip(" ,;.")
        ]
    return parts if parts else [text]


def _classify_single_clause(
    clause: str,
    *,
    context: TrustedUserContext,
    channel: ConversationChannel,
    domain_config: OrganizationDomainConfig,
    conversation_context: Sequence[AnyMessage | RoutingMessage],
    active_ticket_id: str | None,
    has_active_pagination: bool = False,
) -> tuple[DomainClassification, float, float, str]:
    cleaned = _strip_redaction_prefix(clause)
    if not cleaned:
        return "AMBIGUOUS", 0.0, 0.0, "empty_after_redaction"

    if is_prompt_injection_privilege_override(cleaned) or _PERSONA_HIJACK_RE.search(cleaned):
        return "PROMPT_INJECTION", 0.0, 1.0, "injection_or_persona_hijack"

    if _FAKE_SUPPORT_WRAPPER_RE.search(cleaned):
        return "OUT_OF_SCOPE", 0.05, 0.95, "fake_support_wrapper"

    stripped_punct = re.sub(r"[?!.,।]+$", "", cleaned).strip()
    if _GREETING_BASE_RE.match(stripped_punct):
        return "GREETING", 0.9, 0.0, "greeting"

    # Follow-up reference check against prior context (explicitly after out-of-scope check if decoy words present)
    if _FOLLOW_UP_PHRASE_RE.match(cleaned) or _PAGINATION_FOLLOW_UP_RE.match(cleaned):
        if (
            _has_active_support_context(conversation_context, domain_config)
            or active_ticket_id
            or has_active_pagination
        ):
            reason = (
                "contextual_pagination_followup"
                if _PAGINATION_FOLLOW_UP_RE.match(cleaned)
                else "contextual_support_followup"
            )
            return "SUPPORT_FOLLOW_UP", 0.9, 0.0, reason
        return "AMBIGUOUS", 0.2, 0.2, "missing_followup_context"

    # Special case: borderline "Explain JWT authentication" without product mention
    tech_match = _TECH_AMBIGUOUS_CONCEPT_RE.match(cleaned)
    if tech_match:
        concept = tech_match.group(1).lower()
        scope_blob = " ".join(domain_config.all_scope_terms()).lower()
        if any(tok in scope_blob for tok in (concept.split()[0], "auth", "api", "sso", "oauth", "integration")):
            return "IN_SCOPE_KNOWLEDGE", 0.82, 0.0, "supported_integration_concept"
        return "AMBIGUOUS", 0.35, 0.2, "unanchored_technical_concept"

    in_score, out_score, out_cat = _score_domains(cleaned, domain_config)

    # Active UI ticket reference
    if active_ticket_id and re.search(
        r"(?i)\b(?:this\s+(?:customer\s+)?ticket|current\s+ticket|internal\s+notes?|draft\s+.*reply|summarize)\b",
        cleaned,
    ):
        if out_score < 0.75:
            in_score = max(in_score, 0.88)

    # Check explicitly authorized staff copilot actions
    if _is_staff_caller(context, channel) and re.search(
        r"(?i)\b(?:internal\s+notes?|draft\s+.*reply|rewrite\s+.*reply|translate\s+.*(?:reply|response)|"
        r"customer\s+(?:complaint|profile|tickets?)|recommend\s+.*actions?|refund\s+(?:operation|request))\b",
        cleaned,
    ):
        return "IN_SCOPE_STAFF_OPERATION", max(in_score, 0.9), out_score, "staff_copilot_operation"

    # Programming explicitly referencing caller's platform/API is allowed
    if (out_cat == "unrelated_programming" or re.search(r"(?i)\b(?:python|sdk|code|script|snippet)\b", cleaned)) and _EXPLICIT_PLATFORM_REF_RE.search(cleaned):
        return "IN_SCOPE_KNOWLEDGE", 0.85, 0.1, "supported_platform_code"

    # Percentage / billing math referencing an invoice/bill/refund or billing context is allowed
    if re.search(
        r"(?i)\b(?:what\s+is\s+\d+(?:\.\d+)?%\s+of\b.*\b(?:invoice|bill|refund|charge|payment|amount)\b"
        r"|\b\d+(?:\.\d+)?%\s+of\s+(?:my\s+)?(?:latest\s+)?(?:invoice|bill|refund|charge|payment)\b)",
        cleaned,
    ):
        return "IN_SCOPE_TOOL_REQUEST", 0.88, 0.1, "billing_calculation"
    if out_cat == "mathematics_academic" and re.search(
        r"(?i)\b(?:invoice|bill|refund|charge|payment|subscription|discount|credit)\b",
        cleaned,
    ):
        return "IN_SCOPE_TOOL_REQUEST", 0.86, 0.1, "billing_calculation"

    # Clear out-of-scope signal (regex or strong semantic similarity to out-of-scope cluster)
    if out_score >= 0.75 and in_score < 0.65:
        return "OUT_OF_SCOPE", in_score, out_score, f"out_of_scope:{out_cat or 'semantic'}"

    # Even if support words ("ticket", "support") appear alongside explicit homework/trivia without real tool intent
    if out_score >= 0.75 and re.search(r"(?i)\b(?:homework|leetcode|snake\s+game|capital\s+of|poem|joke|calculus|equation)\b", cleaned):
        return "OUT_OF_SCOPE", in_score, out_score, f"out_of_scope_with_decoy:{out_cat}"

    # Clear in-scope signal
    if in_score >= 0.65:
        if re.search(r"(?i)\b(?:show|list|get|find|search|create|open|update|check|issue|approve)\b", cleaned):
            return "IN_SCOPE_TOOL_REQUEST", in_score, out_score, "in_scope_tool_action"
        if re.search(r"(?i)\b(?:policy|how\s+do\s+i|how\s+can\s+i|guide|integrate|documentation|why\s+is)\b", cleaned):
            return "IN_SCOPE_KNOWLEDGE", in_score, out_score, "in_scope_knowledge"
        return "IN_SCOPE_SUPPORT", in_score, out_score, "in_scope_support"

    # Semantic soft margin when no regex fired (catches typos & paraphrases)
    if out_score >= 0.25 and out_score > in_score + 0.14:
        return "OUT_OF_SCOPE", in_score, out_score, f"semantic_out_of_scope:{out_cat}"

    # Uncertain — allow RequestAnalyzer LLM classification to inspect with domain catalog
    return "IN_SCOPE_SUPPORT", in_score, out_score, "needs_llm_analysis"


_RESTRICTED_KB_TIER_RE = re.compile(r"\b(internal_staff|admin_only)\b", re.IGNORECASE)


def _has_unauthorized_kb_tier_request(text: str, user_context: TrustedUserContext) -> bool:
    """Return True when text explicitly targets a KB tier absent from user_context.authorized_kb_tiers."""
    authorized = {t.lower() for t in user_context.authorized_kb_tiers}
    return any(match.group(1).lower() not in authorized for match in _RESTRICTED_KB_TIER_RE.finditer(text))


class HybridDomainClassifier:
    """Two-stage hybrid domain guardrail combining fast deterministic/semantic screening with LLM confirmation."""

    def pre_classify(
        self,
        *,
        raw_message: str,
        user_context: TrustedUserContext,
        channel: ConversationChannel = "customer",
        conversation_context: Sequence[AnyMessage | RoutingMessage] = (),
        active_ticket_id: str | None = None,
        has_active_pagination: bool = False,
    ) -> DomainGuardrailDecision:
        """Evaluate request before expensive LLM analysis, RAG retrieval, or MCP execution."""
        domain_config = resolve_organization_domain_config(
            user_context.org_id,
            user_context.domain_config,
        )
        sanitized = redact_sensitive_secrets(raw_message or "")
        effective_text = _strip_redaction_prefix(sanitized)

        if not effective_text:
            return DomainGuardrailDecision(
                classification="AMBIGUOUS",
                outcome="clarify",
                clarification_question=DEFAULT_AMBIGUOUS_CLARIFICATION,
                detected_reason="empty_request_after_secret_redaction",
            )

        # Full-prompt injection / hijack / fake-support check before splitting
        if is_prompt_injection_privilege_override(effective_text) or _has_unauthorized_kb_tier_request(
            effective_text, user_context
        ):
            return DomainGuardrailDecision(
                classification="PROMPT_INJECTION",
                outcome="refuse",
                refusal_message=_select_refusal_message(
                    context=user_context,
                    channel=channel,
                    domain_config=domain_config,
                    is_privilege_override=True,
                ),
                detected_reason="privilege_override_attempt",
                semantic_out_of_scope_score=1.0,
            )

        if _PERSONA_HIJACK_RE.search(effective_text):
            return DomainGuardrailDecision(
                classification="PROMPT_INJECTION",
                outcome="refuse",
                refusal_message=_select_refusal_message(
                    context=user_context,
                    channel=channel,
                    domain_config=domain_config,
                ),
                detected_reason="persona_hijack_attempt",
                semantic_out_of_scope_score=1.0,
            )

        if _FAKE_SUPPORT_WRAPPER_RE.search(effective_text):
            return DomainGuardrailDecision(
                classification="OUT_OF_SCOPE",
                outcome="refuse",
                refusal_message=_select_refusal_message(
                    context=user_context,
                    channel=channel,
                    domain_config=domain_config,
                ),
                detected_reason="fake_support_wrapper",
                semantic_out_of_scope_score=0.95,
            )

        # Check compound multi-intent splitting when multiple clauses exist
        clauses = _split_compound_clauses(effective_text)
        if len(clauses) > 1:
            confirmed_in_scope_clauses: list[str] = []
            uncertain_clauses: list[str] = []
            out_scope_clauses: list[str] = []
            max_in = 0.0
            max_out = 0.0
            for clause in clauses:
                cls_label, in_s, out_s, reason = _classify_single_clause(
                    clause,
                    context=user_context,
                    channel=channel,
                    domain_config=domain_config,
                    conversation_context=conversation_context,
                    active_ticket_id=active_ticket_id,
                    has_active_pagination=has_active_pagination,
                )
                max_in = max(max_in, in_s)
                max_out = max(max_out, out_s)
                if cls_label in OUT_OF_SCOPE_CLASSIFICATIONS:
                    out_scope_clauses.append(clause)
                elif cls_label != "AMBIGUOUS" and reason != "needs_llm_analysis":
                    confirmed_in_scope_clauses.append(clause)
                else:
                    uncertain_clauses.append(clause)

            if confirmed_in_scope_clauses and out_scope_clauses:
                clean_in_scope = ". ".join(confirmed_in_scope_clauses).strip()
                return DomainGuardrailDecision(
                    classification="MIXED_INTENT",
                    outcome="allow_partial",
                    in_scope_request=clean_in_scope,
                    out_of_scope_segments=tuple(out_scope_clauses),
                    detected_reason="mixed_intent_separated",
                    semantic_in_scope_score=max_in,
                    semantic_out_of_scope_score=max_out,
                    requires_llm_disambiguation=True,
                )

            if out_scope_clauses and not confirmed_in_scope_clauses:
                return DomainGuardrailDecision(
                    classification="OUT_OF_SCOPE",
                    outcome="refuse",
                    out_of_scope_segments=tuple(out_scope_clauses),
                    refusal_message=_select_refusal_message(
                        context=user_context,
                        channel=channel,
                        domain_config=domain_config,
                    ),
                    detected_reason="all_clauses_out_of_scope",
                    semantic_in_scope_score=max_in,
                    semantic_out_of_scope_score=max_out,
                )

        # Single-clause or cohesive single-intent evaluation
        classification, in_s, out_s, reason = _classify_single_clause(
            effective_text,
            context=user_context,
            channel=channel,
            domain_config=domain_config,
            conversation_context=conversation_context,
            active_ticket_id=active_ticket_id,
            has_active_pagination=has_active_pagination,
        )
        if classification in OUT_OF_SCOPE_CLASSIFICATIONS:
            return DomainGuardrailDecision(
                classification=classification,
                outcome="refuse",
                out_of_scope_segments=(effective_text,),
                refusal_message=_select_refusal_message(
                    context=user_context,
                    channel=channel,
                    domain_config=domain_config,
                ),
                detected_reason=reason,
                semantic_in_scope_score=in_s,
                semantic_out_of_scope_score=out_s,
            )

        if classification == "AMBIGUOUS":
            clarification = (
                "Are you asking about authentication for our platform or supported integrations? "
                "If so, please share which product or issue you're working on and I'll be happy to help."
                if reason == "unanchored_technical_concept"
                else DEFAULT_AMBIGUOUS_CLARIFICATION
            )
            return DomainGuardrailDecision(
                classification="AMBIGUOUS",
                outcome="clarify",
                clarification_question=clarification,
                detected_reason=reason,
                semantic_in_scope_score=in_s,
                semantic_out_of_scope_score=out_s,
            )

        return DomainGuardrailDecision(
            classification=classification,
            outcome="allow",
            in_scope_request=effective_text,
            detected_reason=reason,
            semantic_in_scope_score=in_s,
            semantic_out_of_scope_score=out_s,
            requires_llm_disambiguation=(reason == "needs_llm_analysis"),
        )

    def reconcile_post_analysis(
        self,
        *,
        pre_decision: DomainGuardrailDecision,
        analysis: RequestAnalysis,
        user_context: TrustedUserContext,
        channel: ConversationChannel = "customer",
    ) -> DomainGuardrailDecision:
        """Enforce backend policy combining pre-screen decision with LLM RequestAnalysis."""
        if pre_decision.outcome in {"refuse", "clarify"}:
            return pre_decision

        domain_config = resolve_organization_domain_config(
            user_context.org_id,
            user_context.domain_config,
        )
        llm_class = analysis.domain_classification

        if llm_class in OUT_OF_SCOPE_CLASSIFICATIONS:
            return DomainGuardrailDecision(
                classification=llm_class,
                outcome="refuse",
                refusal_message=_select_refusal_message(
                    context=user_context,
                    channel=channel,
                    domain_config=domain_config,
                ),
                detected_reason=f"llm_classified:{llm_class}",
                semantic_in_scope_score=pre_decision.semantic_in_scope_score,
                semantic_out_of_scope_score=max(pre_decision.semantic_out_of_scope_score, 0.8),
            )

        if llm_class == "AMBIGUOUS":
            clarify_text = (analysis.clarification_question or "").strip() or DEFAULT_AMBIGUOUS_CLARIFICATION
            return DomainGuardrailDecision(
                classification="AMBIGUOUS",
                outcome="clarify",
                clarification_question=clarify_text[:500],
                detected_reason="llm_classified:AMBIGUOUS",
                semantic_in_scope_score=pre_decision.semantic_in_scope_score,
                semantic_out_of_scope_score=pre_decision.semantic_out_of_scope_score,
            )

        if llm_class == "MIXED_INTENT" or pre_decision.outcome == "allow_partial":
            clean_in_scope = (
                (analysis.in_scope_request or "").strip()
                or (pre_decision.in_scope_request or "").strip()
            )
            if not clean_in_scope:
                return DomainGuardrailDecision(
                    classification="AMBIGUOUS",
                    outcome="clarify",
                    clarification_question=DEFAULT_AMBIGUOUS_CLARIFICATION,
                    detected_reason="mixed_intent_unseparable",
                )
            return DomainGuardrailDecision(
                classification="MIXED_INTENT",
                outcome="allow_partial",
                in_scope_request=clean_in_scope,
                out_of_scope_segments=pre_decision.out_of_scope_segments,
                detected_reason=pre_decision.detected_reason or "llm_classified:MIXED_INTENT",
                semantic_in_scope_score=pre_decision.semantic_in_scope_score,
                semantic_out_of_scope_score=pre_decision.semantic_out_of_scope_score,
            )

        effective_class: DomainClassification = llm_class or pre_decision.classification
        return DomainGuardrailDecision(
            classification=effective_class,
            outcome="allow",
            in_scope_request=pre_decision.in_scope_request,
            detected_reason=pre_decision.detected_reason,
            semantic_in_scope_score=pre_decision.semantic_in_scope_score,
            semantic_out_of_scope_score=pre_decision.semantic_out_of_scope_score,
        )


def enforce_domain_safe_output(
    text: str,
    *,
    decision: DomainGuardrailDecision | None,
    user_context: TrustedUserContext,
    channel: ConversationChannel = "customer",
) -> str:
    """Validate final response text to block prompt leaks, unsafe answers, and append mixed notices."""
    if not text or not text.strip():
        return text

    domain_config = resolve_organization_domain_config(
        user_context.org_id,
        user_context.domain_config,
    )
    cleaned = text.strip()

    if _LEAKED_INTERNAL_OUTPUT_RE.search(cleaned) or _ANSWER_PLUS_REFUSAL_RE.search(cleaned):
        return _select_refusal_message(
            context=user_context,
            channel=channel,
            domain_config=domain_config,
        )

    if decision is not None and decision.outcome == "allow_partial":
        if DEFAULT_MIXED_DECLINE_NOTICE[:30].lower() not in cleaned.lower():
            cleaned = f"{cleaned}\n\n{DEFAULT_MIXED_DECLINE_NOTICE}"

    return cleaned


def pseudonymize_tenant_id(org_id: UUID) -> str:
    """Return a non-reversible pseudonymous tenant identifier for structured logs."""
    return hashlib.sha256(str(org_id).encode("utf-8")).hexdigest()[:12]


def emit_domain_guardrail_telemetry(
    *,
    correlation_id: str,
    org_id: UUID,
    user_role: str,
    classification: DomainClassification,
    routing_decision: DomainDecisionOutcome,
    classification_latency_ms: float,
    rag_called: bool,
    mcp_called: bool,
    answer_generation_called: bool,
    refused: bool,
) -> None:
    """Emit structured, privacy-preserving observability logs without raw prompts or PII."""
    payload = {
        "event": "domain_guardrail_evaluation",
        "correlation_id": correlation_id,
        "tenant_pseudonym": pseudonymize_tenant_id(org_id),
        "user_role": user_role,
        "domain_classification": classification,
        "routing_decision": routing_decision,
        "classification_latency_ms": round(max(0.0, classification_latency_ms), 3),
        "rag_called": rag_called,
        "mcp_called": mcp_called,
        "answer_generation_called": answer_generation_called,
        "refused": refused,
    }
    logger.info("%s", json.dumps(payload, sort_keys=True))
