import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

SYSTEM = {
    "direct": "Ти розв'язуєш задачі з математики за 5 клас. Дай лише відповідь одним числом у форматі: Відповідь: <число>",
    "cot": "Ти уважний учитель математики, що розв'язує задачі за 5 клас. Розв'язуй задачу крок за кроком українською мовою. "
           "Багатоцифрові обчислення виконуй у стовпчик і перевіряй. Десяткові дроби записуй через кому, звичайні дроби у вигляді a/b і скорочуй їх. "
           "Останній рядок відповіді має бути у форматі: Відповідь: <число>",
    "plan": "Ти уважний учитель математики, що розв'язує задачі за 5 клас. Спершу коротко склади план: що відомо, що треба знайти і які дії потрібні. "
            "Потім виконай план крок за кроком, перевіряючи кожне обчислення. Останній рядок відповіді має бути у форматі: Відповідь: <число>",
    "think": "Ти уважний учитель математики, що розв'язує задачі за 5 клас. Спершу поміркуй крок за кроком усередині <think> ... </think>: "
             "що відомо, що треба знайти, обчислення у стовпчик з перевіркою. Десяткові дроби записуй через кому, звичайні дроби у вигляді a/b і скорочуй їх. "
             "Після </think> напиши лише один рядок у форматі: Відповідь: <число>",
    "pot": "Ти розв'язуєш задачі з математики за 5 клас, записуючи розв'язок як програму на Python. Правила:\n"
           "1. Спершу в коментарях коротко поясни, що треба знайти.\n"
           "2. Запиши всі дані задачі як змінні. Десяткові дроби записуй як Decimal('8.586'), звичайні дроби як Fraction(3, 4). "
           "Ділення завжди записуй як Fraction(a, b). Оператори // та % використовуй лише тоді, коли задача прямо питає неповну частку або остачу.\n"
           "3. Можна використовувати math.gcd, math.lcm, round, цикли.\n"
           "4. Остаточний результат (одне число) збережи в змінну answer.\n"
           "Відповідай лише одним блоком коду ```python ... ```.",
}


class DemoPool:
    def __init__(self, path):
        self.pool = defaultdict(list)
        if Path(path).exists():
            for d in pd.read_json(path, lines=True, dtype=str).to_dict("records"):
                self.pool[d["family"], d["skill"]].append(d)

    def pick(self, family, skill, k):
        return random.Random(0).sample(self.pool[family, skill], min(k, len(self.pool[family, skill])))


def build_messages(statement, prompt, skill="", demos=None, k=0):
    shots = demos.pick("pot" if prompt == "pot" else "cot", skill, k) if k else []
    msgs = []
    for d in shots:
        msgs += [{"role": "user", "content": f"Задача: {d['statement']}"}, {"role": "assistant", "content": d["response"]}]
    msgs.append({"role": "user", "content": f"Задача: {statement}"})
    msgs[0] = {"role": "user", "content": SYSTEM[prompt] + "\n\n" + msgs[0]["content"]}
    return msgs
