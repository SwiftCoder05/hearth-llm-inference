"""Pick which model answers. Rules are deliberately simple and easy to explain."""
import re

HARD = re.compile(
    r"\b(why|how|explain|compare|debug|fix|code|function|write|design|analy[sz]e|prove|solve|"
    r"calculate|step|summari[sz]e|translate|rewrite)\b|[`{}=]|\d\s*[-+*/^]\s*\d",
    re.IGNORECASE,
)
# TinyLlama is fine at short facts but rambles on greetings and open requests
FACT = re.compile(r"^\s*(what|who|when|where|which|name)\b", re.IGNORECASE)
MAX_FAST_WORDS = 12


def route(message, history):
    """Return ("fast" | "quality", reason)."""
    if history:
        return "quality", "follow-up in a conversation"
    if HARD.search(message):
        return "quality", "needs reasoning, code or writing"
    if len(message.split()) > MAX_FAST_WORDS:
        return "quality", "long message"
    if FACT.search(message):
        return "fast", "short factual question"
    return "quality", "not a simple factual question"
