from __future__ import annotations

import argparse
import sys
import shutil
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



# Настройки алгоритма
MIN_BRAND_N = 30
MIN_CATEGORY_N = 100
MIN_GLOBAL_N = 300
MIN_ROBUST_STD = 1e-6
SCORE_THRESHOLD = 4.5
MIN_COUNT_ROWS = 3



# 1. Поиск и чтение входных файлов

def find_input_files(input_path: str | Path) -> list[Path]:
    """Находит все parquet/csv-файлы во входном файле или папке."""
    input_path = Path(input_path)

    if input_path.is_file():
        return [input_path]

    if not input_path.exists():
        raise FileNotFoundError(f"Входной путь не найден: {input_path}")

    patterns = ["*.parquet", "*.csv"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(input_path.rglob(pattern))

    files = [p for p in files if not any("output" in part.lower() for part in p.parts)]
    files = sorted(files)

    if not files:
        raise FileNotFoundError(
            f"В папке {input_path} не найдено файлов .parquet или .csv"
        )

    return files


def read_one_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        id_dtypes = {
            "SubjectID": "string",
            "BrandID": "string",
            "Category1ID": "string",
            "Category2ID": "string",
            "Category3ID": "string",
        }
        return pd.read_csv(path, sep=None, engine="python", dtype=id_dtypes)
    raise ValueError(f"Неподдерживаемый формат файла: {path}")


def load_data(input_path: str | Path) -> pd.DataFrame:
    """Читает все файлы и объединяет их в одну таблицу."""
    files = find_input_files(input_path)
    frames = []
    for file in files:
        print(f"Читаю файл: {file}")
        frames.append(read_one_file(file))

    df = pd.concat(frames, ignore_index=True)
    print(f"Загружено строк: {len(df):,}".replace(",", " "))
    return normalize_columns(df)



# 2. Нормализация данных

def normalize_string_id(series: pd.Series) -> pd.Series:
    """Нормализует идентификаторы и не превращает настоящие пропуски в строку 'nan'."""
    result = series.copy()
    result = result.where(result.notna(), pd.NA)
    result = result.astype("string").str.strip()
    result = result.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "NaN": pd.NA,
            "NAN": pd.NA,
            "None": pd.NA,
            "none": pd.NA,
            "NONE": pd.NA,
            "<NA>": pd.NA,
            "NaT": pd.NA,
        }
    )
    return result


def normalize_text_column(series: pd.Series) -> pd.Series:
    """Нормализует текстовые поля, сохраняя пропуски как pd.NA."""
    result = series.copy()
    result = result.where(result.notna(), pd.NA)
    result = result.astype("string").str.strip()
    result = result.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "NaN": pd.NA,
            "NAN": pd.NA,
            "None": pd.NA,
            "none": pd.NA,
            "NONE": pd.NA,
            "<NA>": pd.NA,
            "NaT": pd.NA,
        }
    )
    return result


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит названия и типы столбцов к единому виду."""
    df = df.copy()

    if "CategoryDelivery" not in df.columns and "CategoryNameDelivery" in df.columns:
        df = df.rename(columns={"CategoryNameDelivery": "CategoryDelivery"})

    required = [
        "SubjectID",
        "QueryText",
        "BrandID",
        "Brand",
        "CategoryDelivery",
        "Weight",
        "researchdate",
        "BrandinDelivery",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"В данных отсутствуют обязательные столбцы: {missing}")

    df["SubjectID"] = normalize_string_id(df["SubjectID"])
    df["BrandID"] = normalize_string_id(df["BrandID"])
    df["Brand"] = normalize_text_column(df["Brand"])
    df["CategoryDelivery"] = normalize_text_column(df["CategoryDelivery"])

    df["Weight"] = to_numeric_safe(df["Weight"])
    df["BrandinDelivery"] = to_numeric_safe(df["BrandinDelivery"])
    df["researchdate"] = pd.to_datetime(df["researchdate"], errors="coerce").dt.strftime("%Y-%m-%d")

    return df


def to_numeric_safe(series: pd.Series) -> pd.Series:
    """Безопасно переводит строковые числа в float."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )


# 3. Отбор строк, которые участвуют в поиске аномалий

def make_detection_base(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Формирует базу строк, которые участвуют в поиске брендовых аномалий."""
    base = df[
        (df["BrandinDelivery"] == 1)
        & df["SubjectID"].notna()
        & df["BrandID"].notna()
        & df["CategoryDelivery"].notna()
        & df["researchdate"].notna()
        & df["Weight"].notna()
        & (df["Weight"] > 0)
    ].copy()

    if verbose:
        print(f"Строк для анализа после фильтра BrandinDelivery=1: {len(base):,}".replace(",", " "))
    return base



# 4. Агрегация до уровня респондент-день-бренд-категория

def aggregate_daily_ots(base: pd.DataFrame) -> pd.DataFrame:
    """Считает daily_ots на уровне SubjectID + researchdate + BrandID + CategoryDelivery."""
    key_day = ["SubjectID", "researchdate"]
    key_trigger = ["SubjectID", "researchdate", "BrandID", "CategoryDelivery"]
    sort_cols = [
        col
        for col in ["SubjectID", "researchdate", "Start", "BrandID", "CategoryDelivery", "QueryText"]
        if col in base.columns
    ]
    base_sorted = base.sort_values(sort_cols, kind="mergesort").copy()

    daily_weight_check = (
        base_sorted.groupby(key_day, as_index=False)
        .agg(
            daily_weight=("Weight", "median"),
            weight_min=("Weight", "min"),
            weight_max=("Weight", "max"),
            weight_nunique=("Weight", lambda s: s.round(6).nunique()),
        )
    )

    inconsistent_weight = daily_weight_check[daily_weight_check["weight_nunique"] > 1]
    if not inconsistent_weight.empty:
        print(
            "Предупреждение: у некоторых SubjectID + researchdate найдено несколько разных Weight. "
            "Для расчета daily_ots используется медианный дневной вес."
        )
        print(
            f"Количество таких пар SubjectID-date: {len(inconsistent_weight):,}".replace(",", " ")
        )

    daily_weight = daily_weight_check[key_day + ["daily_weight"]]

    agg = (
        base_sorted.groupby(key_trigger, as_index=False)
        .agg(
            count_rows=("QueryText", "size"),
            Brand=("Brand", first_not_null),
        )
        .merge(daily_weight, on=key_day, how="left")
    )

    agg["daily_ots"] = agg["daily_weight"] * agg["count_rows"]
    agg["log_ots"] = np.log1p(agg["daily_ots"])

    print(f"Объектов для скоринга: {len(agg):,}".replace(",", " "))
    return agg


def first_not_null(values: Iterable) -> object:
    """Возвращает первое непустое значение из группы."""
    for value in values:
        if pd.notna(value):
            return value
    return np.nan


# 5. Robust-статистики и расчет anomaly score

def robust_stats_frame(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Считает n, median и MAD по log_ots для групп."""
    stats = (
        df.groupby(group_cols, as_index=False)["log_ots"]
        .agg(n="size", median="median")
    )

    tmp = df[group_cols + ["log_ots"]].merge(
        stats[group_cols + ["median"]], on=group_cols, how="left"
    )
    tmp["abs_dev"] = (tmp["log_ots"] - tmp["median"]).abs()

    mad = (
        tmp.groupby(group_cols, as_index=False)["abs_dev"]
        .median()
        .rename(columns={"abs_dev": "mad"})
    )

    stats = stats.merge(mad, on=group_cols, how="left")
    stats["robust_std"] = 1.4826 * stats["mad"]
    stats["typical_daily_ots"] = np.expm1(stats["median"])
    return stats



def add_anomaly_scores(agg: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Добавляет robust score и q95-floor с fallback: бренд → категория → месяц."""
    scored_base = agg.copy()
    scored_base["month_key"] = pd.to_datetime(
        scored_base["researchdate"], errors="coerce"
    ).dt.strftime("%Y-%m")

    # 1) Robust-статистика по бренду внутри месяца.
    brand_stats = robust_stats_frame(
        scored_base,
        ["month_key", "CategoryDelivery", "BrandID"],
    ).add_prefix("brand_")
    brand_stats = brand_stats.rename(
        columns={
            "brand_month_key": "month_key",
            "brand_CategoryDelivery": "CategoryDelivery",
            "brand_BrandID": "BrandID",
        }
    )

    # 2) Robust-статистика по категории внутри месяца.
    category_stats = robust_stats_frame(
        scored_base,
        ["month_key", "CategoryDelivery"],
    ).add_prefix("cat_")
    category_stats = category_stats.rename(
        columns={
            "cat_month_key": "month_key",
            "cat_CategoryDelivery": "CategoryDelivery",
        }
    )

    # 3) Резервная robust-статистика по всему месяцу.
    month_stats = robust_stats_frame(scored_base, ["month_key"]).add_prefix("month_")
    month_stats = month_stats.rename(columns={"month_month_key": "month_key"})

    brand_q95 = (
        scored_base.groupby(["month_key", "CategoryDelivery", "BrandID"], as_index=False)["daily_ots"]
        .quantile(0.95)
        .rename(columns={"daily_ots": "brand_q95_daily_ots"})
    )
    category_q95 = (
        scored_base.groupby(["month_key", "CategoryDelivery"], as_index=False)["daily_ots"]
        .quantile(0.95)
        .rename(columns={"daily_ots": "cat_q95_daily_ots"})
    )
    month_q95 = (
        scored_base.groupby(["month_key"], as_index=False)["daily_ots"]
        .quantile(0.95)
        .rename(columns={"daily_ots": "month_q95_daily_ots"})
    )

    scored = (
        scored_base.merge(brand_stats, on=["month_key", "CategoryDelivery", "BrandID"], how="left")
        .merge(category_stats, on=["month_key", "CategoryDelivery"], how="left")
        .merge(month_stats, on="month_key", how="left")
        .merge(brand_q95, on=["month_key", "CategoryDelivery", "BrandID"], how="left")
        .merge(category_q95, on=["month_key", "CategoryDelivery"], how="left")
        .merge(month_q95, on="month_key", how="left")
    )

    use_brand = (
        (scored["brand_n"] >= MIN_BRAND_N)
        & (scored["brand_robust_std"] > MIN_ROBUST_STD)
    )
    use_category = (
        ~use_brand
        & (scored["cat_n"] >= MIN_CATEGORY_N)
        & (scored["cat_robust_std"] > MIN_ROBUST_STD)
    )
    use_month = (
        ~use_brand
        & ~use_category
        & (scored["month_n"] >= MIN_GLOBAL_N)
        & (scored["month_robust_std"] > MIN_ROBUST_STD)
    )

    scored["stat_source"] = np.select(
        [use_brand, use_category, use_month],
        ["month_brand_category", "month_category", "month_global"],
        default="insufficient_data",
    )

    scored["used_median"] = np.select(
        [use_brand, use_category, use_month],
        [scored["brand_median"], scored["cat_median"], scored["month_median"]],
        default=np.nan,
    )
    scored["used_robust_std"] = np.select(
        [use_brand, use_category, use_month],
        [scored["brand_robust_std"], scored["cat_robust_std"], scored["month_robust_std"]],
        default=np.nan,
    )
    scored["used_n"] = np.select(
        [use_brand, use_category, use_month],
        [scored["brand_n"], scored["cat_n"], scored["month_n"]],
        default=np.nan,
    )
    scored["typical_daily_ots"] = np.where(
        scored["used_median"].notna(),
        np.expm1(scored["used_median"]),
        np.nan,
    )
    scored["score"] = np.where(
        scored["stat_source"] != "insufficient_data",
        (scored["log_ots"] - scored["used_median"]) / scored["used_robust_std"],
        np.nan,
    )

    scored["threshold"] = SCORE_THRESHOLD

    scored["high_ots_floor"] = np.select(
        [use_brand, use_category, use_month],
        [
            scored["brand_q95_daily_ots"],
            scored["cat_q95_daily_ots"],
            scored["month_q95_daily_ots"],
        ],
        default=np.inf,
    )
    scored["floor_source"] = np.select(
        [use_brand, use_category, use_month],
        ["month_brand_category_q95", "month_category_q95", "month_q95"],
        default="insufficient_data",
    )

    valid_floors = scored.loc[
        scored["stat_source"] != "insufficient_data", "high_ots_floor"
    ].replace([np.inf, -np.inf], np.nan).dropna()
    high_ots_floor = float(valid_floors.median()) if not valid_floors.empty else 0.0

    brand_day_total = (
        scored.groupby(["researchdate", "BrandID", "CategoryDelivery"], as_index=False)["daily_ots"]
        .sum()
        .rename(columns={"daily_ots": "brand_day_ots"})
    )
    scored = scored.merge(
        brand_day_total,
        on=["researchdate", "BrandID", "CategoryDelivery"],
        how="left",
    )
    scored["brand_day_share"] = scored["daily_ots"] / scored["brand_day_ots"].replace(0, np.nan)

    return scored, high_ots_floor



# 6. Отбор аномальных брендовых триггеров

def detect_anomalies(scored: pd.DataFrame) -> pd.DataFrame:
    """Отбирает аномальные брендовые триггеры."""
    anomalies = scored[
        (scored["stat_source"] != "insufficient_data")
        & (scored["score"] >= scored["threshold"])
        & (scored["count_rows"] >= MIN_COUNT_ROWS)
        & (scored["daily_ots"] >= scored["high_ots_floor"])
    ].copy()

    if anomalies.empty:
        anomalies["reason"] = pd.Series(dtype=str)
        return anomalies

    anomalies["reason"] = anomalies.apply(make_reason, axis=1)
    anomalies = anomalies.sort_values(
        ["researchdate", "SubjectID", "score"], ascending=[True, True, False]
    )
    return anomalies


def make_reason(row: pd.Series) -> str:
    """Текстовое объяснение для diagnostic-файла."""
    return (
        "Высокий daily_ots по бренду: "
        f"score={row['score']:.2f} >= threshold={row['threshold']:.2f}; "
        f"daily_ots={row['daily_ots']:.2f} >= q95_floor={row['high_ots_floor']:.2f}; "
        f"count_rows={int(row['count_rows'])}; "
        f"stat_source={row['stat_source']}; "
        f"floor_source={row['floor_source']}; "
        f"brand_day_share={row['brand_day_share']:.2%}"
    )




# 7. Сохранение результатов

def plot_empty_placeholder(output_path: str | Path, title: str) -> None:
    """Создает пустой график-заглушку для крайних случаев без данных."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title(title, fontsize=13, pad=18)
    ax.text(
        0.5,
        0.5,
        "Нет строк для анализа после фильтрации",
        ha="center",
        va="center",
        fontsize=12,
        transform=ax.transAxes,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_empty_outputs(output_dir: str | Path) -> None:
    """Создает корректную структуру output, если после фильтрации нет строк для анализа."""
    output_dir = Path(output_dir)

    if output_dir.exists():
        print(f"Удаляю старую папку результатов: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    anomalies_empty = pd.DataFrame(columns=["SubjectID", "researchdate"])
    reasons_empty = pd.DataFrame(
        columns=[
            "SubjectID",
            "researchdate",
            "BrandID",
            "Brand",
            "CategoryDelivery",
            "daily_ots",
            "score",
            "threshold",
            "reason",
            "count_rows",
            "typical_daily_ots",
            "high_ots_floor",
            "stat_source",
            "floor_source",
            "brand_day_share",
            "used_n",
        ]
    )

    anomalies_empty.to_csv(output_dir / "anomalies.csv", index=False, encoding="utf-8-sig")
    reasons_empty.to_csv(output_dir / "anomaly_reasons.csv", index=False, encoding="utf-8-sig")

    plot_empty_placeholder(
        plots_dir / "total_ots_before_after.png",
        "Изменение ежедневного OTS за весь период",
    )
    plot_empty_placeholder(
        plots_dir / "daily_anomaly_count.png",
        "Гистограмма количества удаленных респондент-дней за весь период",
    )
    plot_empty_placeholder(
        plots_dir / "category_ots_change.png",
        "Гистограмма изменения суммарного OTS по категориям за весь период",
    )

    print("Нет строк для анализа после фильтрации. Созданы пустые выходные файлы.")
    print(f"Сохранено: {output_dir / 'anomalies.csv'}")
    print(f"Сохранено: {output_dir / 'anomaly_reasons.csv'}")


def save_outputs(
    df: pd.DataFrame,
    base: pd.DataFrame,
    anomalies_full: pd.DataFrame,
    output_dir: str | Path,
    analytics_brand_id=None,
    analytics_category_delivery: Optional[str] = None,
    analytics_subject_id=None,
    analytics_researchdate: Optional[str] = None,
    build_analytics: bool = False,
) -> None:
    output_dir = Path(output_dir)

    if output_dir.exists():
        print(f"Удаляю старую папку результатов: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    anomaly_pairs = (
        anomalies_full[["SubjectID", "researchdate"]]
        .drop_duplicates()
        .sort_values(["researchdate", "SubjectID"])
    )

    reason_required_cols = [
        "SubjectID",
        "researchdate",
        "BrandID",
        "Brand",
        "CategoryDelivery",
        "daily_ots",
        "score",
        "threshold",
        "reason",
    ]
    reason_extra_cols = [
        "count_rows",
        "typical_daily_ots",
        "high_ots_floor",
        "stat_source",
        "floor_source",
        "brand_day_share",
        "used_n",
    ]
    reason_cols = reason_required_cols + [
        col for col in reason_extra_cols if col in anomalies_full.columns
    ]
    anomaly_reasons = anomalies_full[reason_cols].copy()

    for col in ["daily_ots", "typical_daily_ots", "high_ots_floor"]:
        if col in anomaly_reasons.columns:
            anomaly_reasons[col] = anomaly_reasons[col].round(3)
    for col in ["score", "threshold", "brand_day_share"]:
        if col in anomaly_reasons.columns:
            anomaly_reasons[col] = anomaly_reasons[col].round(4)
    if "used_n" in anomaly_reasons.columns:
        anomaly_reasons["used_n"] = anomaly_reasons["used_n"].round(0).astype("Int64")

    anomaly_pairs.to_csv(output_dir / "anomalies.csv", index=False, encoding="utf-8-sig")
    anomaly_reasons.to_csv(output_dir / "anomaly_reasons.csv", index=False, encoding="utf-8-sig")

    # 1) Строим три обязательных объединенных графика за весь период.
    build_combined_plots(base, anomaly_pairs, plots_dir)

    # 2) Строим те же три графика отдельно по каждому месяцу.
    build_monthly_plots(base, anomaly_pairs, plots_dir)

    if build_analytics:
        build_optional_analytics(
            df=df,
            base=base,
            anomaly_pairs=anomaly_pairs,
            anomalies_full=anomalies_full,
            output_dir=output_dir,
            analytics_brand_id=analytics_brand_id,
            analytics_category_delivery=analytics_category_delivery,
            analytics_subject_id=analytics_subject_id,
            analytics_researchdate=analytics_researchdate,
        )
    else:
        print("Дополнительная аналитика не строится. Для построения используйте --build-analytics")

    print(f"Сохранено: {output_dir / 'anomalies.csv'}")
    print(f"Сохранено: {output_dir / 'anomaly_reasons.csv'}")
    print(f"Сохранены объединенные и помесячные графики в: {plots_dir}")



# 8. Построение обязательных графиков за весь период

def build_date_index_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Возвращает сплошной календарный диапазон дат от min до max researchdate."""
    dt = pd.to_datetime(df["researchdate"], errors="coerce").dropna()
    if dt.empty:
        return pd.DataFrame(columns=["researchdate", "day_label"])

    dates = pd.date_range(start=dt.min().normalize(), end=dt.max().normalize(), freq="D")
    return pd.DataFrame(
        {
            "researchdate": dates.strftime("%Y-%m-%d"),
            "day_label": dates.strftime("%Y-%m-%d"),
        }
    )


def apply_sparse_xticks(ax, x: np.ndarray, labels: list[str], max_ticks: int = 20) -> None:
    """Делает подписи по оси X реже, чтобы длинные графики были читабельными."""
    if len(x) == 0:
        return

    step = max(1, int(np.ceil(len(x) / max_ticks)))
    tick_idx = np.arange(0, len(x), step)
    if len(x) - 1 not in tick_idx:
        tick_idx = np.append(tick_idx, len(x) - 1)

    ax.set_xticks(tick_idx)
    ax.set_xticklabels([labels[i] for i in tick_idx], rotation=90, fontsize=9)


def build_combined_plots(
    base: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    plots_dir: str | Path,
) -> None:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Строю объединенные графики за весь период")
    plot_total_ots_before_after_all(base, anomaly_pairs, plots_dir / "total_ots_before_after.png")
    plot_daily_anomaly_count_all(base, anomaly_pairs, plots_dir / "daily_anomaly_count.png")
    plot_category_ots_change_all(base, anomaly_pairs, plots_dir / "category_ots_change.png")


def plot_total_ots_before_after_all(
    base: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Строит объединенный график общего OTS по дням до и после очистки."""
    marked = add_row_ots_from_daily_weight(
        mark_anomalous_days(base.copy(), anomaly_pairs)
    )

    before = (
        marked.groupby("researchdate", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_before"})
    )
    after = (
        marked[marked["_is_anomaly_day"].isna()]
        .groupby("researchdate", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_after"})
    )

    days = build_date_index_from_df(base)
    plot_df = (
        days.merge(before, on="researchdate", how="left")
        .merge(after, on="researchdate", how="left")
        .fillna({"ots_before": 0, "ots_after": 0})
    )

    avg_before = float(plot_df["ots_before"].mean()) if len(plot_df) else 0.0
    avg_after = float(plot_df["ots_after"].mean()) if len(plot_df) else 0.0
    pct = (avg_after / avg_before * 100) if avg_before > 0 else 0.0

    x = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.plot(x, plot_df["ots_before"], color="red", linewidth=1.8, label="OTS_beforeFilter")
    ax.plot(
        x,
        plot_df["ots_after"],
        color="green",
        linewidth=1.8,
        label="OTS_betweenFilterAndReweighing",
    )
    ax.set_title(
        "Изменение ежедневного OTS за весь период\n"
        "(beforeFiltering - betweenFilteringAndReweighing)\n"
        f"'avg_ots_before' = {avg_before:.2f}, 'avg_ots_after' = {avg_after:.2f}, % = {pct:.2f}",
        fontsize=13,
        pad=18,
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("OTS", fontsize=11)
    apply_sparse_xticks(ax, x, plot_df["day_label"].astype(str).tolist(), max_ticks=18)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.subplots_adjust(top=0.84, bottom=0.20)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_daily_anomaly_count_all(
    base: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Строит объединенную гистограмму числа аномальных респондент-дней по датам."""
    days = build_date_index_from_df(base)

    if anomaly_pairs.empty:
        counts = pd.DataFrame(columns=["researchdate", "anomaly_count"])
        total_removed = 0
        unique_removed = 0
    else:
        counts = (
            anomaly_pairs.groupby("researchdate", as_index=False)["SubjectID"]
            .nunique()
            .rename(columns={"SubjectID": "anomaly_count"})
        )
        total_removed = int(anomaly_pairs[["SubjectID", "researchdate"]].drop_duplicates().shape[0])
        unique_removed = int(anomaly_pairs["SubjectID"].nunique())

    plot_df = days.merge(counts, on="researchdate", how="left").fillna({"anomaly_count": 0})
    x = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(18, 7))
    ax.bar(x, plot_df["anomaly_count"])
    ax.set_title(
        "Гистограмма количества удаленных респондент-дней за весь период\n"
        f"Всего удалено {total_removed} респондент-дней, из них {unique_removed} уникальных респондентов",
        fontsize=13,
        pad=18,
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Количество outlier'ов", fontsize=11)
    apply_sparse_xticks(ax, x, plot_df["day_label"].astype(str).tolist(), max_ticks=18)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, axis="y")

    max_count = int(plot_df["anomaly_count"].max()) if len(plot_df) else 0
    ax.set_ylim(0, max(max_count + 1, 1))
    if max_count <= 10:
        ax.set_yticks(range(0, max(max_count + 1, 1) + 1))

    fig.tight_layout()
    fig.subplots_adjust(top=0.84, bottom=0.20)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_category_ots_change_all(
    base: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Строит объединенный график процентного изменения OTS по категориям."""
    marked = add_row_ots_from_daily_weight(
        mark_anomalous_days(base.copy(), anomaly_pairs)
    )

    before = (
        marked.groupby("CategoryDelivery", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_before"})
    )
    after = (
        marked[marked["_is_anomaly_day"].isna()]
        .groupby("CategoryDelivery", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_after"})
    )

    plot_df = before.merge(after, on="CategoryDelivery", how="left").fillna({"ots_after": 0})
    plot_df["change_pct"] = np.where(
        plot_df["ots_before"] > 0,
        (plot_df["ots_after"] / plot_df["ots_before"] - 1) * 100,
        0,
    )
    plot_df = plot_df.sort_values("CategoryDelivery").reset_index(drop=True)

    n_categories = max(len(plot_df), 1)
    fig_width = max(18, min(28, n_categories * 0.55))
    fig, ax = plt.subplots(figsize=(fig_width, 10))

    x = np.arange(len(plot_df))
    bars = ax.bar(x, plot_df["change_pct"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(
        "Гистограмма изменения суммарного OTS по категориям за весь период, %\n"
        "(beforeFiltering - betweenFilteringAndReweighing)",
        fontsize=13,
        pad=24,
    )
    ax.set_xlabel("Категория", fontsize=11)
    ax.set_ylabel("%", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["CategoryDelivery"].astype(str), rotation=90, fontsize=9)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, axis="y")

    for bar, value in zip(bars, plot_df["change_pct"]):
        if pd.isna(value) or abs(value) < 0.1:
            continue

        x_pos = bar.get_x() + bar.get_width() / 2
        if value >= 0:
            y_pos = value + 0.08
            va = "bottom"
        else:
            y_pos = value - 0.08
            va = "top"

        ax.text(
            x_pos,
            y_pos,
            f"{value:.1f}",
            ha="center",
            va=va,
            fontsize=9,
        )

    if len(plot_df):
        y_min = float(plot_df["change_pct"].min())
        y_max = float(plot_df["change_pct"].max())
    else:
        y_min, y_max = 0.0, 0.0

    lower = min(y_min - 0.8, -0.5)
    upper = max(y_max + 0.8, 0.5)
    ax.set_ylim(lower, upper)

    fig.tight_layout()
    fig.subplots_adjust(top=0.86, bottom=0.36)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# 8. Построение помесячных графиков

def mark_anomalous_days(df: pd.DataFrame, anomaly_pairs: pd.DataFrame) -> pd.DataFrame:
    """Добавляет флаг удаления по SubjectID + researchdate."""
    if anomaly_pairs.empty:
        marked = df.copy()
        marked["_is_anomaly_day"] = np.nan
        return marked

    marked = df.merge(
        anomaly_pairs.assign(_is_anomaly_day=1),
        on=["SubjectID", "researchdate"],
        how="left",
    )
    return marked


def add_row_ots_from_daily_weight(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    key_day = ["SubjectID", "researchdate"]

    daily_weight = (
        result.groupby(key_day, as_index=False)["Weight"]
        .median()
        .rename(columns={"Weight": "daily_weight_for_ots"})
    )

    result = result.merge(daily_weight, on=key_day, how="left")
    result["row_ots"] = result["daily_weight_for_ots"]
    return result


def add_month_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет технические поля month_period и month_str."""
    result = df.copy()
    dt = pd.to_datetime(result["researchdate"], errors="coerce")
    result["month_period"] = dt.dt.to_period("M")
    result["month_str"] = dt.dt.strftime("%m-%Y")
    return result


def month_date_index(month_period: pd.Period) -> pd.DataFrame:
    """Возвращает все календарные дни месяца: YYYY-MM-DD и подпись DD."""
    dates = pd.date_range(
        start=month_period.to_timestamp(),
        end=month_period.to_timestamp(how="end").normalize(),
        freq="D",
    )
    return pd.DataFrame(
        {
            "researchdate": dates.strftime("%Y-%m-%d"),
            "day_label": dates.strftime("%d"),
        }
    )


def build_monthly_plots(
    base: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    plots_dir: str | Path,
) -> None:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    base_m = add_month_columns(base)
    anomaly_m = add_month_columns(anomaly_pairs) if not anomaly_pairs.empty else anomaly_pairs.copy()

    months = (
        base_m[["month_period", "month_str"]]
        .dropna()
        .drop_duplicates()
        .sort_values("month_period")
    )

    for _, row in months.iterrows():
        month_period = row["month_period"]
        month_str = row["month_str"]

        base_month = base_m[base_m["month_period"] == month_period].copy()
        if anomaly_m.empty:
            anomaly_month = anomaly_pairs.copy()
        else:
            anomaly_month = anomaly_m[anomaly_m["month_period"] == month_period][
                ["SubjectID", "researchdate"]
            ].copy()

        print(f"Строю помесячные графики для Month={month_str}")

        # 1) График общего OTS по дням до и после удаления аномальных респондентов.
        plot_total_ots_before_after_month(
            base_month,
            anomaly_month,
            plots_dir / f"allOTS_{month_str}.png",
            month_period,
            month_str,
        )
        # 2) Гистограмма количества удаленных респондентов по дням.
        plot_daily_anomaly_count_month(
            anomaly_month,
            plots_dir / f"anomals_per_day_{month_str}.png",
            month_period,
            month_str,
        )
        # 3) Гистограмма изменения OTS по категориям после удаления аномалий.
        plot_category_ots_change_month(
            base_month,
            anomaly_month,
            plots_dir / f"otsBeforeAndAfter_{month_str}.png",
            month_str,
        )


def plot_total_ots_before_after_month(
    base_month: pd.DataFrame,
    anomaly_pairs_month: pd.DataFrame,
    output_path: str | Path,
    month_period: pd.Period,
    month_str: str,
) -> None:
    """Строит линейный график общего OTS по дням до и после очистки."""
    marked = add_row_ots_from_daily_weight(
        mark_anomalous_days(base_month.copy(), anomaly_pairs_month)
    )

    before = (
        marked.groupby("researchdate", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_before"})
    )
    after = (
        marked[marked["_is_anomaly_day"].isna()]
        .groupby("researchdate", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_after"})
    )

    days = month_date_index(month_period)
    plot_df = (
        days.merge(before, on="researchdate", how="left")
        .merge(after, on="researchdate", how="left")
        .fillna({"ots_before": 0, "ots_after": 0})
    )

    avg_before = float(plot_df["ots_before"].mean()) if len(plot_df) else 0.0
    avg_after = float(plot_df["ots_after"].mean()) if len(plot_df) else 0.0
    pct = (avg_after / avg_before * 100) if avg_before > 0 else 0.0

    x = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(17, 7.5))
    ax.plot(x, plot_df["ots_before"], color="red", linewidth=1.8, label="OTS_beforeFilter")
    ax.plot(
        x,
        plot_df["ots_after"],
        color="green",
        linewidth=1.8,
        label="OTS_betweenFilterAndReweighing",
    )
    ax.set_title(
        f"Month={month_str}. Изменение ежедневного OTS\n"
        f"(beforeFiltering - betweenFilteringAndReweighing)\n"
        f"'avg_ots_before' = {avg_before:.2f}, "
        f"'avg_ots_after' = {avg_after:.2f}, % = {pct:.2f}",
        fontsize=13,
        pad=18,
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("OTS", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["day_label"], rotation=0, fontsize=9)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.subplots_adjust(top=0.82, bottom=0.10)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_daily_anomaly_count_month(
    anomaly_pairs_month: pd.DataFrame,
    output_path: str | Path,
    month_period: pd.Period,
    month_str: str,
) -> None:
    """Строит столбчатый график числа аномальных респондентов по дням."""
    days = month_date_index(month_period)

    if anomaly_pairs_month.empty:
        counts = pd.DataFrame(columns=["researchdate", "anomaly_count"])
        total_removed = 0
        unique_removed = 0
    else:
        counts = (
            anomaly_pairs_month.groupby("researchdate", as_index=False)["SubjectID"]
            .nunique()
            .rename(columns={"SubjectID": "anomaly_count"})
        )
        total_removed = int(anomaly_pairs_month[["SubjectID", "researchdate"]].drop_duplicates().shape[0])
        unique_removed = int(anomaly_pairs_month["SubjectID"].nunique())

    plot_df = days.merge(counts, on="researchdate", how="left").fillna({"anomaly_count": 0})
    x = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(17, 6.5))
    ax.bar(x, plot_df["anomaly_count"])
    ax.set_title(
        f"Month={month_str}. Гистограмма количества удаленных респондент-дней\n"
        f"Всего удалено {total_removed} респондент-дней, из них {unique_removed} уникальных респондентов",
        fontsize=13,
        pad=18,
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Количество outlier'ов", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["day_label"], rotation=0, fontsize=9)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, axis="y")

    max_count = int(plot_df["anomaly_count"].max()) if len(plot_df) else 0
    ax.set_ylim(0, max(max_count + 1, 1))
    if max_count <= 10:
        ax.set_yticks(range(0, max(max_count + 1, 1) + 1))

    fig.tight_layout()
    fig.subplots_adjust(top=0.84, bottom=0.12)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_category_ots_change_month(
    base_month: pd.DataFrame,
    anomaly_pairs_month: pd.DataFrame,
    output_path: str | Path,
    month_str: str,
) -> None:
    """Строит график процентного изменения OTS по CategoryDelivery."""
    marked = add_row_ots_from_daily_weight(
        mark_anomalous_days(base_month.copy(), anomaly_pairs_month)
    )

    before = (
        marked.groupby("CategoryDelivery", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_before"})
    )
    after = (
        marked[marked["_is_anomaly_day"].isna()]
        .groupby("CategoryDelivery", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_after"})
    )

    plot_df = before.merge(after, on="CategoryDelivery", how="left").fillna({"ots_after": 0})
    plot_df["change_pct"] = np.where(
        plot_df["ots_before"] > 0,
        (plot_df["ots_after"] / plot_df["ots_before"] - 1) * 100,
        0,
    )
    plot_df = plot_df.sort_values("CategoryDelivery").reset_index(drop=True)

    n_categories = max(len(plot_df), 1)
    fig_width = max(18, min(28, n_categories * 0.55))
    fig, ax = plt.subplots(figsize=(fig_width, 10))

    x = np.arange(len(plot_df))
    bars = ax.bar(x, plot_df["change_pct"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(
        f"Month={month_str}. Гистограмма изменения суммарного OTS по категориям, %\n"
        f"(beforeFiltering - betweenFilteringAndReweighing)",
        fontsize=13,
        pad=24,
    )
    ax.set_xlabel("Категория", fontsize=11)
    ax.set_ylabel("%", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["CategoryDelivery"].astype(str), rotation=90, fontsize=9)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, axis="y")

    for bar, value in zip(bars, plot_df["change_pct"]):
        if pd.isna(value) or abs(value) < 0.1:
            continue

        x_pos = bar.get_x() + bar.get_width() / 2
        if value >= 0:
            y_pos = value + 0.08
            va = "bottom"
        else:
            y_pos = value - 0.08
            va = "top"

        ax.text(
            x_pos,
            y_pos,
            f"{value:.1f}",
            ha="center",
            va=va,
            fontsize=9,
        )

    if len(plot_df):
        y_min = float(plot_df["change_pct"].min())
        y_max = float(plot_df["change_pct"].max())
    else:
        y_min, y_max = 0.0, 0.0

    lower = min(y_min - 0.8, -0.5)
    upper = max(y_max + 0.8, 0.5)
    ax.set_ylim(lower, upper)

    fig.tight_layout()
    fig.subplots_adjust(top=0.86, bottom=0.36)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# 9. Дополнительные аналитические функции


def plot_before_after_by_dimension_from_marked(
    marked: pd.DataFrame,
    dimension: str,
    output_path: str | Path,
    top_n: int = 20,
    display_name: Optional[str] = None,
) -> pd.DataFrame:
    if dimension not in marked.columns:
        raise ValueError(f"Столбец {dimension} отсутствует в данных")

    label = display_name or dimension

    marked_local = marked.copy()
    marked_local[dimension] = (
        marked_local[dimension]
        .astype("string")
        .fillna("Не указано")
        .replace({"": "Не указано", "nan": "Не указано", "None": "Не указано", "<NA>": "Не указано"})
    )

    before = marked_local.groupby(dimension, dropna=False)["row_ots"].sum().rename("before")
    after = (
        marked_local[marked_local["_is_anomaly_day"].isna()]
        .groupby(dimension, dropna=False)["row_ots"]
        .sum()
        .rename("after")
    )

    result = pd.concat([before, after], axis=1).fillna(0)
    result["change_pct"] = np.where(
        result["before"] > 0,
        (result["after"] / result["before"] - 1) * 100,
        0,
    )
    result = result.sort_values("before", ascending=False).head(top_n)

    plt.figure(figsize=(14, 7))
    x = np.arange(len(result))
    width = 0.4
    plt.bar(x - width / 2, result["before"], width=width, label="До очистки")
    plt.bar(x + width / 2, result["after"], width=width, label="После очистки")
    plt.title(f"OTS до/после по разрезу: {label}")
    plt.xlabel(label)
    plt.ylabel("OTS")
    plt.xticks(x, result.index.astype(str), rotation=90, fontsize=8)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    return result.reset_index()


def get_queries_for_anomaly(
    df: pd.DataFrame,
    subject_id,
    researchdate: str,
) -> pd.DataFrame:
    date_str = pd.to_datetime(researchdate).strftime("%Y-%m-%d")
    result = df[
        (df["SubjectID"].astype(str) == str(subject_id))
        & (df["researchdate"] == date_str)
    ].copy()

    cols = [
        col
        for col in [
            "SubjectID",
            "researchdate",
            "Start",
            "QueryText",
            "BrandID",
            "Brand",
            "CategoryDelivery",
            "ResourceName",
            "ResourceType",
            "UseType",
            "Platform",
            "Weight",
            "BrandinDelivery",
        ]
        if col in result.columns
    ]
    return result[cols].sort_values([c for c in ["Start", "BrandID"] if c in cols])



def plot_brand_ots_before_after_month(
    brand_data_month: pd.DataFrame,
    anomaly_pairs_month: pd.DataFrame,
    brand_id,
    output_path: str | Path,
    month_period: pd.Period,
    month_str: str,
    category_delivery: Optional[str] = None,
) -> pd.DataFrame:
    """Строит график OTS выбранного бренда за один месяц до и после очистки."""
    marked = add_row_ots_from_daily_weight(
        mark_anomalous_days(brand_data_month.copy(), anomaly_pairs_month)
    )

    before = (
        marked.groupby("researchdate", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_before"})
    )
    after = (
        marked[marked["_is_anomaly_day"].isna()]
        .groupby("researchdate", as_index=False)["row_ots"]
        .sum()
        .rename(columns={"row_ots": "ots_after"})
    )

    days = month_date_index(month_period)
    plot_df = (
        days.merge(before, on="researchdate", how="left")
        .merge(after, on="researchdate", how="left")
        .fillna({"ots_before": 0, "ots_after": 0})
    )

    x = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(17, 7))
    ax.plot(x, plot_df["ots_before"], linewidth=1.8, marker="o", label="До очистки")
    ax.plot(x, plot_df["ots_after"], linewidth=1.8, marker="o", label="После очистки")

    title = f"Month={month_str}. OTS по дням для BrandID={brand_id}"
    if category_delivery is not None:
        title += f"\nCategoryDelivery={category_delivery}"

    ax.set_title(title, fontsize=13, pad=18)
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("OTS", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["day_label"], rotation=0, fontsize=9)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.subplots_adjust(top=0.84, bottom=0.12)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    result = plot_df[["researchdate", "ots_before", "ots_after"]].copy()
    result["month"] = month_str
    result["BrandID"] = brand_id
    result["CategoryDelivery"] = category_delivery
    return result


def plot_brand_ots_before_after_by_month(
    df: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    brand_id,
    output_dir: str | Path,
    category_delivery: Optional[str] = None,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base = make_detection_base(df, verbose=False)
    brand_data = base[base["BrandID"].astype(str) == str(brand_id)].copy()
    if category_delivery is not None:
        brand_data = brand_data[brand_data["CategoryDelivery"].astype(str) == str(category_delivery)]

    if brand_data.empty:
        raise ValueError("По выбранному BrandID / CategoryDelivery нет строк")

    brand_m = add_month_columns(brand_data)
    anomaly_m = add_month_columns(anomaly_pairs) if not anomaly_pairs.empty else anomaly_pairs.copy()

    months = (
        brand_m[["month_period", "month_str"]]
        .dropna()
        .drop_duplicates()
        .sort_values("month_period")
    )

    all_results = []
    for _, row in months.iterrows():
        month_period = row["month_period"]
        month_str = row["month_str"]

        brand_month = brand_m[brand_m["month_period"] == month_period].copy()
        if anomaly_m.empty:
            anomaly_month = anomaly_pairs.copy()
        else:
            anomaly_month = anomaly_m[anomaly_m["month_period"] == month_period][
                ["SubjectID", "researchdate"]
            ].copy()

        file_suffix = month_str
        output_path = output_dir / f"selected_brand_ots_before_after_{file_suffix}.png"
        month_result = plot_brand_ots_before_after_month(
            brand_data_month=brand_month,
            anomaly_pairs_month=anomaly_month,
            brand_id=brand_id,
            output_path=output_path,
            month_period=month_period,
            month_str=month_str,
            category_delivery=category_delivery,
        )
        all_results.append(month_result)

    if all_results:
        return pd.concat(all_results, ignore_index=True)
    return pd.DataFrame(columns=["researchdate", "ots_before", "ots_after", "month", "BrandID", "CategoryDelivery"])


def safe_file_name(name: str) -> str:
    """Делает безопасное имя файла из названия аналитического разреза."""
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )



def respondent_dimension_specs(df: pd.DataFrame) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []

    for col, label in [
        ("Пол", "Пол"),
        ("Возраст", "Возраст"),
        ("Регион", "Регион"),
        ("Федеральный_округ", "Федеральный округ"),
        ("Количество_детей", "Количество детей"),
        ("Занятость", "Занятость"),
        ("Доход", "Доход"),
    ]:
        if col in df.columns:
            specs.append((col, label))

    return specs


def build_optional_analytics(
    df: pd.DataFrame,
    base: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    anomalies_full: pd.DataFrame,
    output_dir: str | Path,
    analytics_brand_id=None,
    analytics_category_delivery: Optional[str] = None,
    analytics_subject_id=None,
    analytics_researchdate: Optional[str] = None,
) -> None:
    output_dir = Path(output_dir)
    analytics_dir = output_dir / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)

    marked_for_dimensions = add_row_ots_from_daily_weight(
        mark_anomalous_days(base.copy(), anomaly_pairs)
    )

    # 1) Графики до/после по характеристикам респондентов.
    respondent_dimensions = respondent_dimension_specs(df)

    # 2) Графики до/после по характеристикам ресурсов.
    resource_dimensions = [
        ("ResourceName", "ResourceName"),
        ("ResourceType", "ResourceType"),
        ("Platform", "Platform"),
        ("UseType", "UseType"),
    ]

    # 3) Графики до/после по уровням категорий.
    category_dimensions = [
        ("CategoryDelivery", "CategoryDelivery"),
        ("Category1", "Category1"),
        ("Category2", "Category2"),
        ("Category3", "Category3"),
    ]

    dimension_groups = {
        "respondents": respondent_dimensions,
        "resources": resource_dimensions,
        "categories": category_dimensions,
    }

    for group_name, dimensions in dimension_groups.items():
        group_dir = analytics_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)

        for dimension, display_name in dimensions:
            if dimension not in df.columns:
                print(f"Пропускаю аналитику по {dimension}: столбца нет в данных")
                continue

            safe_name = safe_file_name(display_name)
            png_path = group_dir / f"before_after_{safe_name}.png"
            csv_path = group_dir / f"before_after_{safe_name}.csv"

            try:
                result = plot_before_after_by_dimension_from_marked(
                    marked=marked_for_dimensions,
                    dimension=dimension,
                    output_path=png_path,
                    top_n=20,
                    display_name=display_name,
                )
                result.to_csv(csv_path, index=False, encoding="utf-8-sig")
            except Exception as exc:
                print(f"Не удалось построить аналитику по {dimension}: {exc}")

    # 4) Таблица QueryText для выбранного респондента и дня.
    query_output = analytics_dir / "selected_anomaly_queries.csv"

    selected = None
    if not anomalies_full.empty:
        selected = anomalies_full.sort_values("score", ascending=False).iloc[0]

    if analytics_subject_id is not None and analytics_researchdate is not None:
        selected_subject = analytics_subject_id
        selected_date = analytics_researchdate
        query_selection_mode = "user_selected"
    elif selected is not None:
        selected_subject = selected["SubjectID"]
        selected_date = selected["researchdate"]
        query_selection_mode = "auto_top_anomaly"
    else:
        pd.DataFrame().to_csv(query_output, index=False, encoding="utf-8-sig")
        print("Аномалий нет и респондент/дата не заданы: файл selected_anomaly_queries.csv создан пустым")
        selected_subject = np.nan
        selected_date = np.nan
        query_selection_mode = "empty"

    if query_selection_mode != "empty":
        queries = get_queries_for_anomaly(
            df=df,
            subject_id=selected_subject,
            researchdate=selected_date,
        )
        queries.to_csv(query_output, index=False, encoding="utf-8-sig")

    # 5) Графики OTS по дням для выбранного бренда до и после очистки.
    brand_monthly_table_path = analytics_dir / "selected_brand_ots_before_after_by_month.csv"

    if analytics_brand_id is not None:
        selected_brand = analytics_brand_id
        selected_category = analytics_category_delivery
        brand_selection_mode = "user_selected"
    elif selected is not None:
        selected_brand = selected["BrandID"]
        selected_category = selected["CategoryDelivery"]
        brand_selection_mode = "auto_top_anomaly"
    else:
        selected_brand = np.nan
        selected_category = np.nan
        brand_selection_mode = "empty"

    if brand_selection_mode != "empty":
        try:
            brand_monthly_dir = analytics_dir / "selected_brand_by_month"
            brand_monthly_result = plot_brand_ots_before_after_by_month(
                df=df,
                anomaly_pairs=anomaly_pairs,
                brand_id=selected_brand,
                output_dir=brand_monthly_dir,
                category_delivery=selected_category,
            )
            brand_monthly_result.to_csv(
                brand_monthly_table_path,
                index=False,
                encoding="utf-8-sig",
            )
        except Exception as exc:
            print(f"Не удалось построить помесячные графики по выбранному бренду: {exc}")
    else:
        pd.DataFrame().to_csv(brand_monthly_table_path, index=False, encoding="utf-8-sig")

    pd.DataFrame(
        [
            {
                "query_selection_mode": query_selection_mode,
                "SubjectID": selected_subject,
                "researchdate": selected_date,
                "brand_selection_mode": brand_selection_mode,
                "BrandID": selected_brand,
                "CategoryDelivery": selected_category,
                "score": selected.get("score", np.nan) if selected is not None else np.nan,
                "daily_ots": selected.get("daily_ots", np.nan) if selected is not None else np.nan,
            }
        ]
    ).to_csv(analytics_dir / "selected_anomaly_info.csv", index=False, encoding="utf-8-sig")

    print(f"Сохранены дополнительные аналитические материалы в: {analytics_dir}")



# 10. Запуск решения из командной строки

def run(
    input_path: str | Path,
    output_dir: str | Path,
    analytics_brand_id=None,
    analytics_category_delivery: Optional[str] = None,
    analytics_subject_id=None,
    analytics_researchdate: Optional[str] = None,
    build_analytics: bool = False,
) -> None:
    input_resolved = Path(input_path).resolve()
    output_resolved = Path(output_dir).resolve()
    if output_resolved == input_resolved or output_resolved == Path.cwd().resolve():
        raise ValueError(
            "Папка output не должна совпадать с входной или текущей папкой. "
            "Укажите отдельную папку, например: --output output"
        )

    if (analytics_subject_id is None) != (analytics_researchdate is None):
        raise ValueError(
            "Параметры --analytics-subject-id и --analytics-date нужно указывать вместе"
        )
    if analytics_category_delivery is not None and analytics_brand_id is None:
        raise ValueError(
            "Параметр --analytics-category-delivery можно использовать только вместе с --analytics-brand-id"
        )

    df = load_data(input_path)
    base = make_detection_base(df)
    if base.empty:
        save_empty_outputs(output_dir)
        return

    agg = aggregate_daily_ots(base)
    scored, high_ots_floor = add_anomaly_scores(agg)
    anomalies_full = detect_anomalies(scored)

    anomaly_pairs_count = anomalies_full[["SubjectID", "researchdate"]].drop_duplicates().shape[0]
    print(f"Медианное значение примененного q95-floor для daily_ots: {high_ots_floor:.3f}")
    print(f"Найдено брендовых триггеров: {len(anomalies_full):,}".replace(",", " "))
    print(f"Найдено уникальных пар SubjectID-date: {anomaly_pairs_count:,}".replace(",", " "))

    save_outputs(
        df=df,
        base=base,
        anomalies_full=anomalies_full,
        output_dir=output_dir,
        analytics_brand_id=analytics_brand_id,
        analytics_category_delivery=analytics_category_delivery,
        analytics_subject_id=analytics_subject_id,
        analytics_researchdate=analytics_researchdate,
        build_analytics=build_analytics,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Поиск аномальных респондентов SoS по daily_ots."
    )
    parser.add_argument(
        "--input",
        default=".",
        help="Путь к файлу или папке с parquet/csv-файлами. По умолчанию текущая папка.",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Папка для результатов. По умолчанию output.",
    )
    parser.add_argument(
        "--analytics-brand-id",
        default=None,
        help=(
            "BrandID для дополнительного графика OTS по выбранному бренду. "
            "Если не указан, используется бренд самого сильного аномального триггера."
        ),
    )
    parser.add_argument(
        "--analytics-category-delivery",
        default=None,
        help="Опциональная CategoryDelivery для выбранного BrandID.",
    )
    parser.add_argument(
        "--analytics-subject-id",
        default=None,
        help=(
            "SubjectID для выгрузки QueryText выбранного респондента. "
            "Используется вместе с --analytics-date."
        ),
    )
    parser.add_argument(
        "--analytics-date",
        default=None,
        help=(
            "Дата YYYY-MM-DD для выгрузки QueryText выбранного респондента. "
            "Используется вместе с --analytics-subject-id."
        ),
    )
    parser.add_argument(
        "--build-analytics",
        action="store_true",
        help="Построить дополнительные аналитические материалы из пункта 8.2.",
    )
    parser.add_argument(
        "--skip-analytics",
        action="store_true",
        help="Оставлен для совместимости; при наличии отключает дополнительную аналитику.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        run(
            input_path=args.input,
            output_dir=args.output,
            analytics_brand_id=args.analytics_brand_id,
            analytics_category_delivery=args.analytics_category_delivery,
            analytics_subject_id=args.analytics_subject_id,
            analytics_researchdate=args.analytics_date,
            build_analytics=args.build_analytics and not args.skip_analytics,
        )
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise
