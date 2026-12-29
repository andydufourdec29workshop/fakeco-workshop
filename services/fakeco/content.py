"""What the agent spans record of what was said (OpenTelemetry GenAI semantic conventions): gen_ai.input.messages and gen_ai.output.messages on the
`chat` spans, in the parts format of model.parts, and gen_ai.tool.call.arguments and gen_ai.tool.call.result on the `execute_tool` spans.

The customer's personal data is redacted first: the customer's names (from app.customer.name, with and without accents, in any case), email
addresses, phone numbers, social security numbers and card numbers. So is the word that INTERNALS.md keeps out of all telemetry, which only a
customer's own text could bring in. Ids (customer, account, asset, ticket) stay, because the spans already carry them as attributes.

Each value is kept under MAX_BYTES, because Honeycomb rejects an event that has a string field over 64 KB. Long texts and tool results are cut, and
the messages stay valid JSON. Recording never fails the work it describes. FAKECO_GENAI_CONTENT=off turns it off.
"""
import functools, json, logging, re, unicodedata

from . import config

log = logging.getLogger("fakeco.content")
MAX_BYTES = 48_000
CUTS = (4000, 1000, 250, 60)   # every text, argument and tool result is cut to these lengths in turn, until the messages fit
KEEP = {"role", "type", "id", "name", "finish_reason"}   # never cut
TRUNCATED = "app.gen_ai.content.truncated"   # true on a span when one of its values was cut to fit
FORBIDDEN = re.compile("mo" "ov", re.IGNORECASE)   # written in two parts, so this file does not hold the word either
# Each pattern starts with a lookbehind, so a match starts only at the edge of a word: the time stays linear in the length of the text.
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}")
CARD = re.compile(r"(?<![\w-])\d{4}([ -]?)\d{4}\1\d{4}\1\d{1,7}(?![\w-])")
SSN = re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")
PHONE = re.compile(r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])")


def _json(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)


def _plain(s):
    """s without accents: Tomás -> Tomas."""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


@functools.lru_cache(maxsize=1024)
def _names(full_name):
    """A pattern for a customer's names: the full name and each part of it, with and without accents, in any case."""
    names = {full_name.strip(), *full_name.split()}
    names = sorted({v for n in names for v in (n, _plain(n)) if len(v) >= 2}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.IGNORECASE) if names else None


def _card(m):
    """[CARD] for a number that passes the Luhn check, as card numbers do; anything else stays."""
    digits = [int(c) for c in m.group(0) if c.isdigit()]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(reversed(digits)))
    return "[CARD]" if 13 <= len(digits) <= 19 and total % 10 == 0 else m.group(0)


def redact_text(s, customer_name=""):
    s = PHONE.sub("[PHONE]", SSN.sub("[SSN]", CARD.sub(_card, EMAIL.sub("[EMAIL]", s))))   # emails first: an address holds the name too
    s = FORBIDDEN.sub("[REDACTED]", s)
    names = _names(customer_name) if customer_name.strip() else None
    return names.sub("[CUSTOMER_NAME]", s) if names else s


def redact(v, customer_name=""):
    """v with the personal data replaced in every string in it. Keys stay."""
    if isinstance(v, str):
        return redact_text(v, customer_name)
    if isinstance(v, list):
        return [redact(x, customer_name) for x in v]
    if isinstance(v, dict):
        return {k: redact(x, customer_name) for k, x in v.items()}
    return v


def _cut(s, n):
    return s if len(s) <= n else f"{s[:n]}… [{len(s) - n} more characters]"


def _shorten(v, n):
    if isinstance(v, str):
        return _cut(v, n)
    if isinstance(v, list):
        return [_shorten(x, n) for x in v]
    if isinstance(v, dict):
        return {k: x if k in KEEP else _shorten(x, n) for k, x in v.items()}
    return v


def _fits(s):
    return len(s.encode()) <= MAX_BYTES


def _head(s):
    """The start of s that fits, when nothing else does. It is no longer valid JSON then."""
    head = s.encode()[:MAX_BYTES - 40].decode("utf-8", "ignore")
    return f"{head}… [{len(s) - len(head)} more characters]"


def messages_json(messages, customer_name=""):
    """(JSON, cut) for messages in the parts format, redacted and under MAX_BYTES. If cutting every value is not enough, the oldest messages after
    the first are left out."""
    msgs = redact(messages, customer_name)
    s = _json(msgs)
    if _fits(s):
        return s, False
    for n in CUTS:
        short = _shorten(msgs, n)
        s = _json(short)
        if _fits(s):
            return s, True
    while len(short) > 2 and not _fits(s):
        short = short[:1] + short[2:]
        s = _json(short)
    return (s if _fits(s) else _head(s)), True


def value_text(v, customer_name=""):
    """(text, cut) for a tool's arguments or result, redacted and under MAX_BYTES: a string as it is, anything else as JSON."""
    v = redact(v, customer_name)
    s = v if isinstance(v, str) else _json(v)
    return (s, False) if _fits(s) else (_head(s), True)


def _set(span, key, make, v, attrs):
    if not config.genai_content():
        return
    try:
        s, cut = make(v, (attrs or {}).get("app.customer.name") or "")
        span.set_attribute(key, s)
        if cut:
            span.set_attribute(TRUNCATED, True)
    except Exception:   # what a span records must never stop the work it describes
        log.exception("could not record %s", key)


def set_messages(span, key, messages, attrs):
    """Set gen_ai.input.messages or gen_ai.output.messages on span. attrs: what is known about the run; its app.customer.name is redacted."""
    _set(span, key, messages_json, messages, attrs)


def set_value(span, key, v, attrs):
    """Set gen_ai.tool.call.arguments or gen_ai.tool.call.result on span. attrs: what is known about the run; its app.customer.name is redacted."""
    _set(span, key, value_text, v, attrs)
