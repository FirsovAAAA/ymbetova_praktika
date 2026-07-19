import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent

RANDOM_SEED = 20260525
COUNT = 1000
MIN_VALUE = -10000
MAX_VALUE = 10000


def generate_series() -> pd.Series:
    rng = np.random.default_rng(RANDOM_SEED)
    data = rng.integers(MIN_VALUE, MAX_VALUE + 1, size=COUNT)
    return pd.Series(data, name="values")


def round_to_hundreds(value: int) -> int:
    return int(math.floor((value + 50) / 100) * 100)


def calculate_statistics(series: pd.Series) -> dict:
    counts = series.value_counts()
    repeated_values_count = int((counts > 1).sum())

    return {
        "Минимальное значение": int(series.min()),
        "Количество повторяющихся значений": repeated_values_count,
        "Максимальное значение": int(series.max()),
        "Сумма чисел": int(series.sum()),
        "Среднеквадратическое отклонение": float(series.std(ddof=0)),
    }


def create_dataframe(series: pd.Series) -> pd.DataFrame:
    sorted_ascending = np.sort(series.values)
    sorted_descending = sorted_ascending[::-1]

    return pd.DataFrame({
        "Исходные значения": series.values,
        "Сортировка по возрастанию": sorted_ascending,
        "Сортировка по убыванию": sorted_descending,
    })


def save_text_files(series: pd.Series, df: pd.DataFrame, stats: dict) -> None:
    series.to_csv(
        OUTPUT_DIR / "dataset_values.csv",
        index=False,
        encoding="utf-8-sig"
    )

    np.savetxt(
        OUTPUT_DIR / "dataset_values.txt",
        series.values,
        fmt="%d"
    )

    df.to_csv(
        OUTPUT_DIR / "analysis_table.csv",
        index=False,
        encoding="utf-8-sig"
    )

    df.to_excel(
        OUTPUT_DIR / "analysis_table.xlsx",
        index=False
    )

    lines = ["Стандартные числовые характеристики набора данных Series:"]

    for key, value in stats.items():
        if isinstance(value, float):
            lines.append(f"{key}: {value:.4f}")
        else:
            lines.append(f"{key}: {value}")

    stats_text = "\n".join(lines)

    print("\n" + stats_text)

    (OUTPUT_DIR / "statistical_summary.txt").write_text(
        stats_text,
        encoding="utf-8"
    )


def save_line_chart(series: pd.Series) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(series.values)
    plt.title("Линейный график исходных значений")
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "line_chart_values.png", dpi=300)
    plt.close()


def save_histogram(series: pd.Series) -> None:
    rounded = series.apply(round_to_hundreds)

    plt.figure(figsize=(10, 5))
    plt.hist(rounded.values, bins=40, edgecolor="black")
    plt.title("Гистограмма значений, округленных до сотен")
    plt.xlabel("Значение, округленное до сотен")
    plt.ylabel("Частота")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "histogram_rounded_values.png", dpi=300)
    plt.close()


def save_sorted_chart(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(
        df["Сортировка по возрастанию"].values,
        label="По возрастанию"
    )

    plt.plot(
        df["Сортировка по убыванию"].values,
        label="По убыванию"
    )

    plt.title("Сравнение отсортированных значений")
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sorted_values_comparison.png", dpi=300)
    plt.close()


def main() -> None:
    series = generate_series()
    df = create_dataframe(series)
    stats = calculate_statistics(series)

    print("\nПервые 20 строк DataFrame:\n")
    print(df.head(20))

    save_text_files(series, df, stats)

    save_line_chart(series)
    save_histogram(series)
    save_sorted_chart(df)

    print("\nФайлы успешно сохранены:")
    print("dataset_values.csv")
    print("dataset_values.txt")
    print("analysis_table.csv")
    print("analysis_table.xlsx")
    print("statistical_summary.txt")
    print("line_chart_values.png")
    print("histogram_rounded_values.png")
    print("sorted_values_comparison.png")


if __name__ == "__main__":
    main()

