"""Choose a first action from the current question. Unclear requests go to Groq."""

import re


ROUTE_LABELS = {
    "greeting": "Local greeting",
    "calculator": "Local calculation",
    "pdf": "Explicit PDF request",
    "always": "Always mode",
    "skip_pdf": "PDFs excluded for this question",
    "model": "Model decision",
}
LOCAL_ROUTES = {"greeting", "calculator"}

# Full-string matches keep instructions like "Explain how 2 * 3 works" with the LLM.
_GREETING = re.compile(r"(?:hello|hey|hi)(?: there)?[!.? ]*")
_NUMBER = r"[+-]?(?:[0-9]{1,7}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})"
_OPERATIONS = {
    "+": "add", "plus": "add",
    "-": "subtract", "minus": "subtract",
    "*": "multiply", "×": "multiply", "x": "multiply",
    "times": "multiply", "multiplied by": "multiply",
    "/": "divide", "÷": "divide", "divided by": "divide",
}
_EXPRESSION = re.compile(
    r"(?:please )?(?:(?:what is|what's|calculate|compute|evaluate) )?"
    rf"({_NUMBER}) *({'|'.join(map(re.escape, _OPERATIONS))}) *({_NUMBER})"
    r" *[?=.]?"
)

# Look for an actual source reference. "What is a PDF?" is just a topic.
_NOUN = r"(?:pdfs?|documents?|files?|notes)\b"
_KIND = r"(?:uploaded|attached|saved|selected)"
_NAMED = rf"(?:(?:my|our|the|this|these) (?:{_KIND} )?|{_KIND} ){_NOUN}"
_SOURCE = rf"(?:{_NAMED}|pdfs?\b)"
_EXCLUDE = re.compile(
    r"\b(?:without (?:(?:using|searching(?: in)?|checking|reading|consulting|referring to) )?"
    r"|(?:do not|don't|dont|never) (?:use|search(?: in)?|read|check|consult|refer to|look in) "
    r"|ignore |skip |exclude |not (?:based on|from) |no )(?:any )?" + _SOURCE
    + r"|^not in " + _SOURCE + r"(?:$|[,.! ])"
)
_EXPLICIT = re.compile(
    r"\b(?:according to|based on|as per|using|use|refer to|look up in|search|check|"
    r"summari[sz]e|compare|read|summary of) " + _SOURCE
    + r"|\b(?:in|from|of) " + _NAMED
    + r"|\bwhat (?:does|do) " + _SOURCE + r" (?:say|explain|mention|cover|define)\b"
)
# The model can use earlier messages to turn a follow-up into a standalone query.
_FOLLOW_UP = re.compile(r"\b(?:it|its|those|them|their|the same|what about|how about)\b")


def choose_route(question, scope):
    """Return the route and optional calculator arguments. No I/O or API calls."""
    if not isinstance(question, str):
        return "model", None
    text = " ".join(question.casefold().replace("’", "'").replace("−", "-").split())
    if _EXCLUDE.search(text):
        return "skip_pdf", None
    if scope.get("files") and scope.get("mode") == "Always":
        return "always", None
    if _GREETING.fullmatch(text):
        return "greeting", None

    match = _EXPRESSION.fullmatch(text)
    if match:
        left, operator, right = match.groups()
        return "calculator", {
            "a": float(left), "b": float(right), "operation": _OPERATIONS[operator]
        }

    if (scope.get("files") and scope.get("mode") == "Auto"
            and _EXPLICIT.search(text) and not _FOLLOW_UP.search(text)):
        return "pdf", None
    return "model", None
