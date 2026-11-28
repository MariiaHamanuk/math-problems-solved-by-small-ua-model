import sys
from fractions import Fraction

sys.path.insert(0, "src")

from mathslm.answers import canonical, format_value, parse_answer
from mathslm.data import load
from mathslm.executor import extract_code, run_program
from mathslm.synth import generate


def test_canonical():
    assert canonical("1 220") == "1220"
    assert canonical("17,70", "5,4 + 12,3") == "17.7"
    assert canonical("0,5", "207 : 10") == "1/2"
    assert canonical("18/24") == "3/4"
    assert format_value(Fraction(1012, 10 ** 6), "1,012 : 1000") == "0.001012"


def test_parse():
    assert parse_answer("867 + 244 = 1111\nВідповідь: 1 111") == "1111"
    assert parse_answer("**Відповідь:** 15,2 км", "5,7 + 9,5") == "15.2"
    assert parse_answer(r"Відповідь: \frac{2}{3}") == "2/3"
    assert parse_answer("отже 42") == "42"


def test_executor():
    assert run_program(extract_code("```python\nanswer = Decimal('26.38') - Decimal('23.3')\n```")) == Fraction(308, 100)
    assert run_program("answer = 0.1 + 0.2") == Fraction(3, 10)
    assert run_program("answer = 1/0") is None
    assert run_program("while True: pass", timeout=1) is None


def test_train_answers_roundtrip():
    df = load("train")
    assert all(canonical(a, s) == a for s, a in zip(df.statement, df.answer))


def test_synth():
    assert all(canonical(r["answer"], r["statement"]) == r["answer"] for r in generate(20, seed=1))
