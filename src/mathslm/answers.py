import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

NUM = re.compile(r"-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def to_fraction(s):
    s = str(s).replace("−", "-").replace(",", ".").replace("\u00a0", "").replace("\u202f", "").replace(" ", "").rstrip(".")
    try:
        num, _, den = s.partition("/")
        return Fraction(Decimal(num)) / Fraction(Decimal(den or "1"))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def format_value(v, statement=""):
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1 and re.search(r"\d,\d", statement):
        return format(Decimal(v.numerator) / Decimal(v.denominator), "f").rstrip("0").rstrip(".")
    return f"{v.numerator}/{v.denominator}"


def canonical(s, statement=""):
    v = to_fraction(s)
    return None if v is None else format_value(v, statement)


def parse_answer(text, statement=""):
    text = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", (text or "").replace("**", ""))
    pos = text.lower().rfind("відповідь")
    m = NUM.search(text, pos) if pos >= 0 else None
    tok = m.group(0) if m else (NUM.findall(text) or [None])[-1]
    return None if tok is None else canonical(tok, statement)
