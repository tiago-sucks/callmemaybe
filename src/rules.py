"""Rules that say which text the LLM is allowed to write for a value."""

import re

# One character of a JSON string: a normal one, or an escape such as \n
CHARACTER = r'([^"\\\x00-\x1f]|\\["\\/nrt])'

# Text that is not finished yet, but can still become a correct value
UNFINISHED = {
    "number": r"-?([0-9]+(\.[0-9]*)?)?",
    "integer": r"-?[0-9]*",
    "string": CHARACTER + r"*\\?",
}

# A correct value, then the character that ends it, then anything: one token
# can hold several characters, for example the token ",
FINISHED = {
    "number": r"(-?[0-9]+(\.[0-9]+)?)[,}].*",
    "integer": r"(-?[0-9]+)[,}].*",
    "string": "(" + CHARACTER + '*)".*',
}


def get_finished(kind: str, text: str) -> str | None:
    """Return the value without its ending, or None if it is not finished."""
    match = re.fullmatch(FINISHED[kind], text, re.DOTALL)
    return match.group(1) if match else None


def is_valid(kind: str, text: str) -> bool:
    """Tell if text is a complete value or the beginning of one."""
    if re.fullmatch(UNFINISHED[kind], text):
        return True
    return get_finished(kind, text) is not None
