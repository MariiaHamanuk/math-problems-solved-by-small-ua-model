import math
import random
from decimal import Decimal
from fractions import Fraction

from .answers import format_value

R = random.Random()


def dec(x):
    return format(x.normalize(), "f").replace(".", ",")


def rand_dec(lo, hi, places):
    return Decimal(R.randint(lo * 10 ** places, hi * 10 ** places)) / 10 ** places


def n_add():
    a, b = R.randint(100, 99999), R.randint(100, 99999)
    t = R.choice(["Обчисли: {a} + {b}", "Знайди суму чисел {a} і {b}.", "Додай: {a} + {b}"])
    return t.format(a=a, b=b), a + b


def n_sub():
    a, b = sorted([R.randint(100, 99999), R.randint(100, 99999)], reverse=True)
    t = R.choice(["Обчисли: {a} - {b}", "Знайди різницю чисел {a} і {b}.", "Від {a} відніми {b}."])
    return t.format(a=a, b=b), a - b


def n_mul():
    a, b = R.randint(12, 999), R.randint(11, 99)
    t = R.choice(["Обчисли: {a} × {b}", "Знайди добуток чисел {a} і {b}."])
    return t.format(a=a, b=b), a * b


def n_div():
    b = R.randint(2, 99)
    q = R.randint(11, 999)
    t = R.choice(["Обчисли: {a} : {b}", "Знайди частку чисел {a} і {b}."])
    return t.format(a=b * q, b=b), q


def n_divrem():
    b = R.randint(2, 25)
    a = R.randint(b + 1, 999)
    if R.random() < 0.5:
        return f"Знайди остачу від ділення {a} на {b}.", a % b
    return f"Знайди неповну частку від ділення {a} на {b}.", a // b


def n_order():
    a, b, c = R.randint(2, 99), R.randint(2, 12), R.randint(2, 12)
    k = R.choice([0, 1, 2, 3])
    if k == 0:
        return f"Обчисли: {a} + {b} × {c}", a + b * c
    if k == 1:
        a = max(a, b * c + R.randint(0, 50))
        return f"Обчисли: {a} - {b} × {c}", a - b * c
    if k == 2:
        d = R.randint(2, 9)
        return f"Обчисли: ({a} + {b}) × {d}", (a + b) * d
    return f"Обчисли: {a} + {b * c} : {c}", a + b


def n_power():
    base = R.randint(2, 12)
    exp = R.choice([2, 3]) if base <= 9 else 2
    sup = {2: "²", 3: "³"}[exp]
    c = R.randint(1, 99)
    if R.random() < 0.5:
        return f"Обчисли: {base}{sup} + {c}", base ** exp + c
    c = min(c, base ** exp)
    return f"Обчисли: {base}{sup} - {c}", base ** exp - c


def n_round():
    n = R.randint(100, 999999)
    place, unit = R.choice([("десятків", 10), ("сотень", 100), ("тисяч", 1000)])
    val = (n + unit // 2) // unit * unit
    return f"Округли число {n} до {place}.", val


def n_divtest():
    d = R.choice([2, 3, 5, 9, 10])
    nums = [R.randint(100, 999) for _ in range(8)]
    cnt = sum(x % d == 0 for x in nums)
    return f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?", cnt


def n_gcd():
    g = R.randint(2, 30)
    a, b = g * R.randint(1, 12), g * R.randint(1, 12)
    if a == b:
        b += g
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", math.gcd(a, b)


def n_lcm():
    a, b = R.randint(2, 40), R.randint(2, 40)
    if a == b:
        b += 1
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", math.lcm(a, b)


def d_add():
    p = R.choice([1, 2, 3])
    a, b = rand_dec(0, 99, p), rand_dec(0, 99, R.choice([1, 2, 3]))
    return f"Обчисли: {dec(a)} + {dec(b)}", Fraction(a + b)


def d_sub():
    a, b = sorted([rand_dec(0, 99, R.choice([1, 2, 3])), rand_dec(0, 99, R.choice([1, 2, 3]))], reverse=True)
    return f"Обчисли: {dec(a)} - {dec(b)}", Fraction(a - b)


def d_mul10():
    k = R.choice([10, 100, 1000])
    if R.random() < 0.8:
        a = rand_dec(0, 99, R.choice([1, 2, 3]))
        a_s = dec(a)
    else:
        a = Decimal(R.randint(1, 999))
        a_s = str(a)
    if R.random() < 0.5:
        return f"Обчисли: {a_s} × {k}", Fraction(a * k)
    return f"Обчисли: {a_s} : {k}", Fraction(a) / k


def f_reduce():
    g = R.randint(2, 15)
    num, den = R.randint(1, 15), R.randint(2, 20)
    if num >= den:
        num, den = den - 1 if den > 1 else 1, den
    fr = Fraction(num, den)
    a, b = fr.numerator * g, fr.denominator * g
    q = R.choice([0, 1, 2])
    if q == 0:
        return f"Скороти дріб {a}/{b} повністю. Який чисельник має скорочений дріб?", Fraction(a, b).numerator
    if q == 1:
        return f"Скороти дріб {a}/{b} повністю. Який знаменник має скорочений дріб?", Fraction(a, b).denominator
    return f"На яке найбільше число можна скоротити дріб {a}/{b}?", math.gcd(a, b)


def f_mixed():
    den = R.randint(2, 12)
    num = den * R.randint(1, 12) + R.randint(1, den - 1)
    if R.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {num}/{den}.", num // den
    return (f"Запиши неправильний дріб {num}/{den} мішаним числом. Яка в нього дробова частина?",
            Fraction(num % den, den))


def eq_add_sub():
    x, a = R.randint(1, 999), R.randint(1, 999)
    k = R.choice([0, 1, 2, 3])
    if k == 0:
        eq = f"x + {a} = {x + a}"
    elif k == 1:
        eq = f"{a} + x = {x + a}"
    elif k == 2:
        eq = f"x - {a} = {x}"
        x = x + a
    else:
        eq = f"{x + a} - x = {a}"
    return f"Розв'яжи рівняння: {eq}", x


def eq_mul():
    x, a = R.randint(2, 99), R.randint(2, 30)
    form = R.choice(["x × {a} = {p}", "{a} × x = {p}", "x : {a} = {x}", "{p} : x = {a}"])
    eq = form.format(a=a, p=a * x, x=x)
    ans = a * x if form == "x : {a} = {x}" else x
    return f"Розв'яжи рівняння: {eq}", ans


LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1_000_000}
LEN_NAMES = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_IN = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах"}
MASS = {"г": 1, "кг": 1000, "ц": 100_000, "т": 1_000_000}
MASS_NAMES = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_IN = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах"}


def _convert(units, names, ins, big_pairs):
    a, b = R.sample(list(units), 2)
    if R.random() < 0.35:
        big, small = R.choice(big_pairs)
        x, y = R.randint(1, 20), R.randint(1, units[big] // units[small] - 1)
        return f"Запиши в {ins[small]}: {x} {big} {y} {small}.", x * units[big] // units[small] + y
    ratio = Fraction(units[a], units[b])
    if ratio >= 1:
        x = R.randint(1, 60)
    else:
        x = R.randint(1, 60) * ratio.denominator
    return f"Переведи {x} {a} у {names[b]}.", x * ratio


def u_len():
    return _convert(LEN, LEN_NAMES, LEN_IN, [("м", "см"), ("км", "м"), ("м", "дм"), ("дм", "мм"), ("см", "мм")])


def u_mass():
    return _convert(MASS, MASS_NAMES, MASS_IN, [("кг", "г"), ("т", "кг"), ("т", "ц"), ("ц", "кг")])


def u_time():
    kind = R.choice([0, 1, 2, 3])
    if kind == 0:
        h = R.randint(1, 48)
        return f"Переведи {h} год у хвилини.", 60 * h
    if kind == 1:
        m = R.randint(1, 60)
        return f"Переведи {m * 60} с у хвилини.", m
    if kind == 2:
        h, m = R.randint(1, 23), R.randint(1, 59)
        return f"Запиши в хвилинах: {h} год {m} хв.", 60 * h + m
    d = R.randint(1, 10)
    return f"Скільки годин у {d} добах?" if d > 1 else "Скільки годин в одній добі?", 24 * d


def g_area():
    u = R.choice(["см", "м", "мм", "дм"])
    if R.random() < 0.5:
        s = R.randint(2, 40)
        return f"Площа квадрата дорівнює {s * s} {u}². Знайди довжину сторони.", s
    a, b = R.randint(2, 50), R.randint(2, 50)
    return f"Площа прямокутника дорівнює {a * b} {u}², а одна з його сторін {a} {u}. Знайди іншу сторону.", b


def g_perim():
    u = R.choice(["см", "м", "мм", "дм"])
    if R.random() < 0.5:
        s = R.randint(2, 200)
        return f"Периметр квадрата дорівнює {4 * s} {u}. Знайди довжину сторони.", s
    a, b = R.randint(2, 100), R.randint(2, 100)
    return f"Периметр прямокутника дорівнює {2 * (a + b)} {u}, а його довжина {a} {u}. Знайди ширину.", b


def g_vol():
    u = R.choice(["см", "м", "дм"])
    a, b, c = R.randint(2, 20), R.randint(2, 20), R.randint(2, 20)
    if R.random() < 0.5:
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {a * b * c} {u}³, площа його основи {a * b} {u}². "
                f"Знайди висоту.", c)
    return f"Знайди об'єм прямокутного паралелепіпеда з вимірами {a} {u}, {b} {u} і {c} {u}.", a * b * c


def p_pct():
    p = R.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    base = R.randint(2, 40) * 20
    part = Fraction(base * p, 100)
    if part.denominator != 1:
        base *= part.denominator
        part = Fraction(base * p, 100)
    k = R.choice([0, 1, 2])
    if k == 0:
        return f"Знайди {p}% від числа {base}.", part
    if k == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", base
    return f"У класі зібрали {base} кг макулатури, з них {p}% зібрали хлопці. Скільки кілограмів зібрали хлопці?", part


def avg():
    k = R.randint(2, 6)
    mean = R.randint(5, 90)
    vals = [mean + R.randint(-10, 10) for _ in range(k - 1)]
    last = mean * k - sum(vals)
    if last <= 0:
        return avg()
    vals.append(last)
    R.shuffle(vals)
    if R.random() < 0.5:
        return f"Знайди середнє арифметичне чисел {', '.join(map(str, vals[:-1]))} і {vals[-1]}.", mean
    return (f"За кілька днів учень прочитав таку кількість сторінок: {', '.join(map(str, vals))}. "
            f"Скільки сторінок у середньому він читав за день?", mean)


def motion():
    v, t = R.randint(3, 90), R.randint(2, 12)
    unit, tu = R.choice([("км", "год"), ("м", "хв")])
    k = R.choice([0, 1, 2, 3])
    if k == 0:
        return f"Велосипедист їде зі сталою швидкістю {v} {unit}/{tu}. Яку відстань він подолає за {t} {tu}? Відповідь дай у {unit}.", v * t
    if k == 1:
        return f"Автобус проїхав {v * t} {unit} за {t} {tu}. Знайди його швидкість у {unit}/{tu}.", v
    if k == 2:
        return f"Пішохід рухається зі швидкістю {v} {unit}/{tu}. За скільки {tu} він подолає {v * t} {unit}?", t
    w = R.randint(3, 90)
    return (f"Із двох міст назустріч одне одному одночасно вирушили два автомобілі зі швидкостями {v} {unit}/{tu} і {w} {unit}/{tu}. "
            f"Через {t} {tu} вони зустрілися. Яка відстань між містами, у {unit}?"), (v + w) * t


def word1():
    a, b = R.randint(2, 99), R.randint(2, 30)
    k = R.choice([0, 1, 2, 3])
    if k == 0:
        return f"В одній коробці {a} олівців. Скільки олівців у {b} таких коробках?", a * b
    if k == 1:
        return f"{a * b} цукерок розклали порівну в {b} пакетів. Скільки цукерок у кожному пакеті?", a
    if k == 2:
        return f"У бібліотеці було {a * 10} книжок, привезли ще {b * 7}. Скільки книжок стало?", a * 10 + b * 7
    a, b = max(a, b) * 5, min(a, b)
    return f"На полиці стояло {a} банок, взяли {b}. Скільки банок залишилося?", a - b


def word2():
    k = R.choice([0, 1, 2])
    if k == 0:
        a = R.randint(300, 999)
        b, c = R.randint(10, a // 2), R.randint(10, a // 2)
        return f"На складі було {a} мішків борошна. У понеділок вивезли {b} мішків, а у вівторок {c}. Скільки мішків залишилося?", a - b - c
    if k == 1:
        n, p, m, q = R.randint(2, 20), R.randint(5, 90), R.randint(2, 20), R.randint(5, 90)
        return f"Купили {n} книжок по {p} грн і {m} блокнотів по {q} грн. Скільки гривень заплатили за все?", n * p + m * q
    n, p, s = R.randint(2, 12), R.randint(5, 40), R.randint(1, 20)
    return f"У кожній з {n} корзин по {p} груш. З'їли {s} груш. Скільки груш лишилося?", n * p - s


GENERATORS = {
    "N-ADD-MULTI": n_add, "N-SUB-MULTI": n_sub, "N-MUL-MULTI": n_mul, "N-DIV-MULTI": n_div,
    "N-DIVREM": n_divrem, "N-ORDER": n_order, "N-POWER": n_power, "N-ROUND": n_round,
    "N-DIVTEST": n_divtest, "N-GCD": n_gcd, "N-LCM": n_lcm,
    "D-ADD": d_add, "D-SUB": d_sub, "D-MUL10": d_mul10, "F-REDUCE": f_reduce, "F-MIXED": f_mixed,
    "EQ-ADD-SUB": eq_add_sub, "EQ-MUL": eq_mul, "U-LEN": u_len, "U-MASS": u_mass, "U-TIME": u_time,
    "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol,
    "P-PCT": p_pct, "AVG": avg, "MOTION": motion, "WORD-1": word1, "WORD-2": word2,
}


def generate(n_per_skill, seed=0, weights=None, exclude=()):
    R.seed(seed)
    seen, rows = set(exclude), []
    for skill, gen in GENERATORS.items():
        made = 0
        while made < n_per_skill * (weights or {}).get(skill, 1):
            st, ans = gen()
            if st in seen:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):06d}", "skill": skill, "statement": st,
                         "answer": format_value(Fraction(ans), st)})
            made += 1
    return rows
