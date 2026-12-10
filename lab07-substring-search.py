#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ алгоритмов поиска подстрок. Вариант 10.

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию. Сложность O(nm).

    Эталон для сверки остальных алгоритмов: прост настолько, что в его
    корректности легко убедиться. Считайте каждое сравнение символов.
    """
    if not pattern or len(pattern) > len(text):
        return [], 0
    result: list[int] = []
    comparisons = 0
    for start in range(len(text) - len(pattern) + 1):
        for j, char in enumerate(pattern):
            comparisons += 1
            if text[start + j] != char:
                break
        else:
            result.append(start)
    return result, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Сложность построения: O(m).
    """
    pi = [0] * len(pattern)
    for i in range(1, len(pattern)):
        j = pi[i - 1]
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта. Сложность O(n + m).

    После найденного вхождения продолжайте по префикс-функции —
    перекрывающиеся вхождения не должны теряться.
    """
    if not pattern or len(pattern) > len(text):
        return [], 0
    pi = prefix_function(pattern)
    result: list[int] = []
    comparisons = 0
    j = 0
    for i, char in enumerate(text):
        while j > 0:
            comparisons += 1
            if char == pattern[j]:
                break
            j = pi[j - 1]
        if j == 0:
            comparisons += 1
            if char != pattern[0]:
                continue
        j += 1
        if j == len(pattern):
            result.append(i - len(pattern) + 1)
            j = pi[j - 1]
    return result, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей не гарантирует равенства строк (коллизии).
    Средняя сложность O(n + m), худшая при множестве коллизий — O(nm).
    """
    m, n = len(pattern), len(text)
    if not pattern or m > n:
        return [], 0

    high = pow(base, m - 1, mod)
    pattern_hash = 0
    window_hash = 0
    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod

    result: list[int] = []
    comparisons = 0
    for start in range(n - m + 1):
        if pattern_hash == window_hash:
            for j in range(m):
                comparisons += 1
                if text[start + j] != pattern[j]:
                    break
            else:
                result.append(start)
        if start < n - m:
            window_hash = (window_hash - ord(text[start]) * high) % mod
            window_hash = (window_hash * base + ord(text[start + m])) % mod
    return result, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Используется Бойером–Муром для сдвига.
    """
    return {char: i for i, char in enumerate(pattern)}


def good_suffix_table(pattern: str) -> list[int]:
    """Сильная эвристика хорошего суффикса; shift[k] — сдвиг после
    несовпадения перед уже совпавшим суффиксом pattern[k:]."""
    m = len(pattern)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    i, j = m, m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по эвристике
    плохого символа (сдвиг всегда не меньше 1).

    Эвристика хорошего суффикса — дополнительное требование уровня «10»
    рубрики; добавьте её отдельной таблицей и берите максимум сдвигов.
    На типичных данных работает сублинейно по числу проверенных символов;
    худшая сложность данной реализации — O(nm).
    """
    m, n = len(pattern), len(text)
    if not pattern or m > n:
        return [], 0
    last = bad_char_table(pattern)
    good = good_suffix_table(pattern)
    result: list[int] = []
    comparisons = 0
    start = 0
    while start <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[start + j]:
                break
            j -= 1
        if j < 0:
            result.append(start)
            start += good[0]
        else:
            bad_shift = max(1, j - last.get(text[start + j], -1))
            start += max(bad_shift, good[j + 1])
    return result, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном."""
    # эталон сам по себе должен вести себя ожидаемо
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    # префикс-функция: классические примеры (проверьте вручную на бумаге)
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон (инвариант заготовки)"

    # сверка с эталоном на случайных строках над малым алфавитом:
    # короткий алфавит провоцирует и перекрытия, и коллизии хешей
    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0
    # Даже с намеренно крошечным модулем Рабин–Карп не принимает коллизию:
    # после совпадения хешей выполняется посимвольная проверка.
    for pattern in ("aa", "ab", "ba", "bb"):
        assert rabin_karp_search("abbaabba", pattern, base=2, mod=3)[0] == \
               reference_occurrences("abbaabba", pattern)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

# небольшой лексикон для естественно-подобного текста (частоты символов
# и длины слов ближе к обычному тексту, чем равномерный случайный шум)
LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int, output_dir: Path) -> list[dict[str, object]]:
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]
    rows: list[dict[str, object]] = []
    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            # шаблон берём из самого текста (вхождение гарантировано)
            # и дополнительно вставляем ещё несколько копий
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                print(f"  {name:<12} вхождений = {len(occurrences):>5}  "
                      f"сравнений = {comparisons:>10}  t = {t:.6f} c")
                rows.append({
                    "text_type": text_name,
                    "pattern_length": m,
                    "algorithm": name,
                    "occurrences": len(occurrences),
                    "comparisons": comparisons,
                    "median_time_s": t,
                })
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "lab07-results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    make_graphs(rows, output_dir / "lab07-graphs.png")
    return rows


def make_graphs(rows: list[dict[str, object]], path: Path) -> None:
    import matplotlib.pyplot as plt

    text_types = ("малый алфавит (ab)", "естественно-подобный")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row_i, text_type in enumerate(text_types):
        algorithms = list(dict.fromkeys(str(r["algorithm"]) for r in rows))
        for algorithm in algorithms:
            subset = [r for r in rows if r["text_type"] == text_type
                      and r["algorithm"] == algorithm]
            subset.sort(key=lambda r: int(r["pattern_length"]))
            xs = [int(r["pattern_length"]) for r in subset]
            axes[row_i, 0].plot(xs, [int(r["comparisons"]) for r in subset],
                                marker="o", label=algorithm)
            axes[row_i, 1].plot(xs, [float(r["median_time_s"]) for r in subset],
                                marker="o", label=algorithm)
        for col, title in enumerate(("Сравнения символов", "Медианное время")):
            ax = axes[row_i, col]
            ax.set_title(f"{text_type}: {title}")
            ax.set_xlabel("длина шаблона")
            ax.set_yscale("log")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
        axes[row_i, 0].set_ylabel("число сравнений")
        axes[row_i, 1].set_ylabel("время, с")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--output-dir", type=Path, default=Path("lab07-output"))
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed, args.output_dir)


if __name__ == "__main__":
    main()
