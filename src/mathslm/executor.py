import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

CODE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)

PRELUDE = "import math\nfrom fractions import Fraction\nfrom decimal import Decimal\n"
EPILOGUE = """
_v = answer
if isinstance(_v, float):
    _v = Decimal(repr(round(_v, 9)))
_v = Fraction(_v)
print("@@", _v.numerator, _v.denominator)
"""


def extract_code(text):
    blocks = CODE.findall(text or "")
    return blocks[-1] if blocks else None


def run_program(code, timeout=5):
    if not code:
        return None
    try:
        out = subprocess.run([sys.executable, "-I", "-c", PRELUDE + code + EPILOGUE],
                             capture_output=True, text=True, timeout=timeout).stdout
        n, d = out[out.rindex("@@") + 2:].split()
        return Fraction(int(n), int(d))
    except (subprocess.TimeoutExpired, ValueError):
        return None


def run_programs(codes):
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(run_program, codes))
