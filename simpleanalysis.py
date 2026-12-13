"""SimpleAnalysis: генерация, очистка и анализ целочисленного набора данных."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon


MIN_VALUE = -10_000
MAX_VALUE = 10_000
DATA_COUNT = 1_000
DEFAULT_SEED = 2026
PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


def clean_numeric_values(
    values: Iterable[Any], lower: int = MIN_VALUE, upper: int = MAX_VALUE
) -> tuple[list[int], int]:
    """Оставляет конечные целые числа заданного диапазона; возвращает число отбраковок."""
    clean: list[int] = []
    rejected = 0

    for raw_value in values:
        if raw_value is None or isinstance(raw_value, bool):
            rejected += 1
            continue

        try:
            number = float(str(raw_value).strip())
        except (TypeError, ValueError):
            rejected += 1
            continue

        if not math.isfinite(number) or not number.is_integer():
            rejected += 1
            continue
        if number < lower or number > upper:
            rejected += 1
            continue

        clean.append(int(number))

    return clean, rejected


def generate_series(seed: int = DEFAULT_SEED) -> tuple[pd.Series, int]:
    """Создаёт детерминированный Series из 1000 целых значений [-10000, 10000]."""
    generator = np.random.default_rng(seed)
    raw_values = generator.integers(
        low=MIN_VALUE,
        high=MAX_VALUE + 1,
        size=DATA_COUNT,
        dtype=np.int64,
    )
    clean_values, rejected = clean_numeric_values(raw_values)
    series = pd.Series(clean_values, name="Исходный ряд", dtype="int64")
    series.index = pd.RangeIndex(start=1, stop=len(series) + 1, name="Номер")
    return series, rejected


def round_to_hundreds(values: Iterable[int]) -> np.ndarray:
    """Округляет до сотен по математическому правилу, половины — от нуля."""
    numbers = np.asarray(list(values), dtype=np.int64)
    rounded_positive = ((numbers + 50) // 100) * 100
    rounded_negative = -(((-numbers + 50) // 100) * 100)
    return np.where(numbers >= 0, rounded_positive, rounded_negative)


def calculate_statistics(series: pd.Series, rejected: int) -> dict[str, int | float]:
    """Считает показатели, заданные в индивидуальном задании."""
    if series.empty:
        raise ValueError("После очистки не осталось числовых значений.")

    frequencies = series.value_counts(sort=False)
    repeated_frequencies = frequencies[frequencies > 1]

    return {
        "count": int(series.size),
        "rejected_count": int(rejected),
        "minimum": int(series.min()),
        "maximum": int(series.max()),
        "sum": int(series.sum()),
        "sample_standard_deviation": float(series.std(ddof=1)),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "duplicate_occurrences_after_first": int(series.duplicated(keep="first").sum()),
        "distinct_values_repeated": int(repeated_frequencies.size),
        "items_in_repeated_groups": int(repeated_frequencies.sum()),
    }


def create_line_plot(series: pd.Series, destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(11, 4.7))
    axis.plot(series.index, series.values, color="#176B87", linewidth=0.8)
    axis.set_title("Исходный ряд из 1000 целых значений")
    axis.set_xlabel("Порядковый номер")
    axis.set_ylabel("Значение")
    axis.set_xlim(1, len(series))
    axis.grid(True, color="#DCE5EA", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def create_histogram(series: pd.Series, destination: Path) -> None:
    rounded = round_to_hundreds(series.values)
    bin_edges = np.arange(MIN_VALUE - 50, MAX_VALUE + 151, 100)
    figure, axis = plt.subplots(figsize=(11, 4.7))
    axis.hist(rounded, bins=bin_edges, color="#79B7A5", edgecolor="white", linewidth=0.45)
    axis.set_title("Распределение значений после округления до сотен")
    axis.set_xlabel("Округлённое значение")
    axis.set_ylabel("Частота")
    axis.grid(axis="y", color="#DCE5EA", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def create_sorted_plot(series: pd.Series, ascending: np.ndarray, descending: np.ndarray, destination: Path) -> None:
    positions = np.arange(1, len(series) + 1)
    figure, axis = plt.subplots(figsize=(11, 4.7))
    axis.plot(positions, ascending, label="По возрастанию", color="#176B87", linewidth=1.15)
    axis.plot(positions, descending, label="По убыванию", color="#D17A36", linewidth=1.15)
    axis.set_title("Сортировка исходного ряда")
    axis.set_xlabel("Позиция после сортировки")
    axis.set_ylabel("Значение")
    axis.legend(frameon=False)
    axis.grid(True, color="#DCE5EA", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _rounded_box(axis: plt.Axes, center: tuple[float, float], width: float, height: float, text: str, face: str = "#EAF2F5") -> None:
    x, y = center
    patch = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=face,
        edgecolor="#315A69",
        linewidth=1.1,
    )
    axis.add_patch(patch)
    axis.text(x, y, text, ha="center", va="center", fontsize=9, color="#18333D", wrap=True)


def _diamond(axis: plt.Axes, center: tuple[float, float], width: float, height: float, text: str) -> None:
    x, y = center
    axis.add_patch(
        Polygon(
            [(x, y + height / 2), (x + width / 2, y), (x, y - height / 2), (x - width / 2, y)],
            closed=True,
            facecolor="#FFF4D6",
            edgecolor="#8A6D27",
            linewidth=1.1,
        )
    )
    axis.text(x, y, text, ha="center", va="center", fontsize=8.5, color="#423719", wrap=True)


def _arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float], label: str | None = None, label_pos: tuple[float, float] | None = None) -> None:
    axis.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "-|>", "color": "#526E79", "lw": 1.15, "shrinkA": 1, "shrinkB": 1},
    )
    if label and label_pos:
        axis.text(*label_pos, label, fontsize=8, color="#3B5964", ha="center", va="center")


def create_cleaning_flowchart(destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.5, 6.5))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    _rounded_box(axis, (0.50, 0.94), 0.25, 0.065, "Начало", "#DDF1E6")
    _rounded_box(axis, (0.50, 0.80), 0.52, 0.085, "Получить очередное значение исходного набора")
    _diamond(axis, (0.50, 0.64), 0.42, 0.13, "Можно преобразовать\nзначение в число?")
    _diamond(axis, (0.50, 0.43), 0.44, 0.14, "Число конечное, целое\nи в диапазоне [-10000; 10000]?")
    _rounded_box(axis, (0.80, 0.57), 0.28, 0.085, "Отбросить значение\nи увеличить счётчик", "#FCE6E4")
    _rounded_box(axis, (0.80, 0.35), 0.28, 0.085, "Отбросить значение\nи увеличить счётчик", "#FCE6E4")
    _rounded_box(axis, (0.50, 0.22), 0.48, 0.085, "Добавить целое значение\nв очищенный ряд", "#E2EDF9")
    _rounded_box(axis, (0.50, 0.07), 0.52, 0.075, "Конец: чистый ряд и число отбракованных значений", "#DDF1E6")
    _arrow(axis, (0.50, 0.905), (0.50, 0.845))
    _arrow(axis, (0.50, 0.755), (0.50, 0.705))
    _arrow(axis, (0.50, 0.575), (0.50, 0.50), "да", (0.53, 0.54))
    _arrow(axis, (0.71, 0.64), (0.80, 0.61), "нет", (0.75, 0.66))
    _arrow(axis, (0.72, 0.43), (0.80, 0.39), "нет", (0.75, 0.45))
    _arrow(axis, (0.50, 0.36), (0.50, 0.265), "да", (0.53, 0.315))
    _arrow(axis, (0.50, 0.175), (0.50, 0.11))
    _arrow(axis, (0.80, 0.52), (0.80, 0.40))
    _arrow(axis, (0.80, 0.30), (0.62, 0.105))
    axis.text(0.5, 0.995, "Блок-схема очистки данных", ha="center", va="top", fontsize=13, fontweight="bold", color="#18333D")
    figure.tight_layout()
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def create_processing_flowchart(destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.5, 7.0))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    steps = [
        (0.90, "Сгенерировать 1000 целых значений\nс фиксированным начальным числом"),
        (0.75, "Проверить и очистить значения"),
        (0.60, "Сформировать pandas Series"),
        (0.45, "Рассчитать статистики и частоты повторов"),
        (0.30, "Построить DataFrame: исходный,\nвозрастающий и убывающий ряды"),
        (0.15, "Сохранить CSV, сводку и три графика"),
    ]
    _rounded_box(axis, (0.50, 0.98), 0.23, 0.055, "Начало", "#DDF1E6")
    for y, text in steps:
        _rounded_box(axis, (0.50, y), 0.63, 0.085, text)
    _rounded_box(axis, (0.50, 0.025), 0.23, 0.055, "Конец", "#DDF1E6")
    _arrow(axis, (0.50, 0.95), (0.50, 0.945))
    for upper_y, lower_y in zip([step[0] for step in steps], [step[0] for step in steps][1:]):
        _arrow(axis, (0.50, upper_y - 0.045), (0.50, lower_y + 0.045))
    _arrow(axis, (0.50, 0.105), (0.50, 0.055))
    axis.text(0.5, 0.995, "Блок-схема обработки данных", ha="center", va="top", fontsize=13, fontweight="bold", color="#18333D")
    figure.tight_layout()
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)


def format_integer(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def format_decimal(value: float) -> str:
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def run_analysis(seed: int, output_dir: Path) -> dict[str, int | float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    series, rejected = generate_series(seed)
    statistics = calculate_statistics(series, rejected)
    ascending = np.sort(series.values)
    descending = ascending[::-1]
    frame = pd.DataFrame(
        {
            "Исходный ряд": series.values,
            "По возрастанию": ascending,
            "По убыванию": descending,
        },
        index=pd.RangeIndex(start=1, stop=len(series) + 1, name="Номер"),
    )

    frame.to_csv(output_dir / "simpleanalysis_data.csv", sep=";", encoding="utf-8-sig")
    (output_dir / "simpleanalysis_statistics.json").write_text(
        json.dumps(
            {
                **statistics,
                "seed": seed,
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "matplotlib_version": matplotlib.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_lines = [
        "SimpleAnalysis — результаты анализа",
        f"Начальное число генератора: {seed}",
        f"Размер набора после очистки: {format_integer(int(statistics['count']))}",
        f"Отбраковано значений: {format_integer(int(statistics['rejected_count']))}",
        f"Минимум: {format_integer(int(statistics['minimum']))}",
        f"Максимум: {format_integer(int(statistics['maximum']))}",
        f"Сумма: {format_integer(int(statistics['sum']))}",
        f"Выборочное стандартное отклонение: {format_decimal(float(statistics['sample_standard_deviation']))}",
        f"Среднее арифметическое: {format_decimal(float(statistics['mean']))}",
        f"Медиана: {format_decimal(float(statistics['median']))}",
        f"Повторы сверх первого вхождения: {format_integer(int(statistics['duplicate_occurrences_after_first']))}",
        f"Различных повторяющихся значений: {format_integer(int(statistics['distinct_values_repeated']))}",
        f"Элементов в повторяющихся группах: {format_integer(int(statistics['items_in_repeated_groups']))}",
        "\nПервые 15 значений исходного ряда:",
        ", ".join(str(int(value)) for value in series.iloc[:15]),
    ]
    (output_dir / "simpleanalysis_statistics.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    create_line_plot(series, output_dir / "01_исходный_ряд.png")
    create_histogram(series, output_dir / "02_гистограмма_сотни.png")
    create_sorted_plot(series, ascending, descending, output_dir / "03_сортировка.png")
    create_cleaning_flowchart(output_dir / "04_блок-схема_очистки.png")
    create_processing_flowchart(output_dir / "05_блок-схема_обработки.png")

    print("\n".join(summary_lines))
    print(f"\nФайлы сохранены в: {output_dir}")
    return statistics


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ целочисленного набора SimpleAnalysis")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="начальное число генератора")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="папка результатов")
    args = parser.parse_args()
    run_analysis(args.seed, args.output_dir.resolve())


if __name__ == "__main__":
    main()
