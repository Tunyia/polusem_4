# Полусеместровый контроль №4 - поиск аномальных респондентов SoS.

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

# Параметры алгоритма (фиксированы до запуска, не подбираются по % удалений)

# Идентификатор Хampel: robust z-score внутри (день, бренд, категория)
HAMPEL_K = 3.5
HAMPEL_K_EVENT = 4.5

# Минимальное отклонение от "равной доли" OTS бренда
DEVIATION_MIN = 2.0
# В event days ужесточаем robust_z; share-фильтр отсеивает фоновую активность
DEVIATION_MIN_EVENT = 2.0
SHARE_MIN_EVENT = 0.15

# Сглаживание доли (Laplace / Bayesian smoothing для малых брендов)
SHARE_ALPHA = 10

# День рыночного всплеска бренда: OTS >= 3× медианы за 7 предыдущих дней
EVENT_GROWTH_RATIO = 3.0

# Подтверждение: глобальный score (среднее percentile rank) > 0.94
SCORE_CONFIRM = 0.94

# Масштаб MAD (согласованность с нормальным распределением) и нижняя граница
MAD_SCALE = 1.4826
GROUP_COLS = ["researchdate", "BrandID", "CategoryDelivery"]

SCORE_WEIGHTS = {
    "deviation": 0.40,
    "robust_z": 0.25,
    "share": 0.15,
    "persistence": 0.20,
}

# Доп. аналитика (п. 8.2): True - строит все доп. графики при запуске
RUN_EXTRA_ANALYTICS = True


def resolve_input_folder(base_dir: Path) -> Path:
    """input_data в проекте или data_train из папки с заданием."""
    candidates = [
        base_dir / "input_data",
        base_dir.parent / "4 полусем 1 курс" / "data_train",
    ]
    for folder in candidates:
        if folder.is_dir() and list(folder.glob("month=*/*.parquet")):
            return folder
    return candidates[0]


def load_raw_data(input_folder: Path) -> pd.DataFrame:
    parquet_files = sorted(
        f for f in input_folder.glob("month=*/*.parquet") if f.is_file()
    )
    if not parquet_files:
        raise FileNotFoundError(
            f"Не найдены parquet-файлы month=*/*.parquet в {input_folder}"
        )

    parts: list[pd.DataFrame] = []
    for file in parquet_files:
        if file.name.startswith("._") or file.name.startswith("~$"):
            continue
        try:
            chunk = pd.read_parquet(file)
            if not chunk.empty:
                parts.append(chunk)
        except Exception as exc:
            print(f"[WARN] Не удалось прочитать {file}: {exc}")

    if not parts:
        raise ValueError("Не удалось загрузить ни одного parquet-файла.")

    df = pd.concat(parts, ignore_index=True)
    df["researchdate"] = pd.to_datetime(df["researchdate"], errors="coerce")
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")

    if "BrandinDelivery" in df.columns:
        df = df[df["BrandinDelivery"] == 1].copy()

    cat_col = "CategoryDelivery" if "CategoryDelivery" in df.columns else "CategoryNameDelivery"
    if cat_col == "CategoryNameDelivery":
        df = df.rename(columns={"CategoryNameDelivery": "CategoryDelivery"})

    df = df[df["CategoryDelivery"].notna()].copy()
    df = df[df["researchdate"].notna()].copy()
    df = df[df["Weight"].notna()].copy()
    return df


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["SubjectID", "researchdate", "BrandID", "Brand", "CategoryDelivery"]

    agg = (
        data.groupby(group_cols, as_index=False)
        .agg(count_rows=("QueryText", "size"), Weight=("Weight", "first"))
    )
    agg["daily_ots"] = agg["count_rows"] * agg["Weight"]

    brand_day = (
        agg.groupby(["researchdate", "BrandID", "CategoryDelivery"], as_index=False)
        .agg(
            brand_day_ots=("daily_ots", "sum"),
            unique_users=("SubjectID", "nunique"),
        )
    )
    return agg.merge(brand_day, on=["researchdate", "BrandID", "CategoryDelivery"])


def add_share(df: pd.DataFrame, alpha: float = SHARE_ALPHA) -> pd.DataFrame:
    df = df.copy()
    df["share"] = (df["daily_ots"] + alpha) / (
        df["brand_day_ots"] + alpha * df["unique_users"]
    )
    return df


def add_deviation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    expected_share = 1.0 / df["unique_users"]
    df["deviation"] = df["share"] / (expected_share + 1e-9)
    return df


def robust_z(series: pd.Series) -> pd.Series:
    values = series.to_numpy(dtype=float)
    med = np.median(values)
    mad = median_abs_deviation(values)
    # Нижняя граница MAD: защита от взрыва z-score при MAD -> 0 в малых группах
    mad_scaled = max(mad * MAD_SCALE, med * 0.05, 1.0)
    return pd.Series((values - med) / mad_scaled, index=series.index)


def add_robust_z(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["robust_z"] = df.groupby(
        ["researchdate", "BrandID", "CategoryDelivery"]
    )["daily_ots"].transform(robust_z)
    return df


def add_event_days(df: pd.DataFrame) -> pd.DataFrame:
    hist = (
        df.groupby(["researchdate", "BrandID", "CategoryDelivery"], as_index=False)
        .agg(total=("brand_day_ots", "sum"))
        .sort_values(["BrandID", "CategoryDelivery", "researchdate"])
    )
    hist["baseline"] = hist.groupby(["BrandID", "CategoryDelivery"])["total"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).median()
    )
    hist["growth"] = hist["total"] / (hist["baseline"] + 1.0)
    hist["is_event"] = hist["growth"] > EVENT_GROWTH_RATIO

    return df.merge(
        hist[["researchdate", "BrandID", "CategoryDelivery", "is_event"]],
        on=["researchdate", "BrandID", "CategoryDelivery"],
        how="left",
    ).fillna({"is_event": False})


def add_persistence(df: pd.DataFrame, raw_data: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    activity = (
        raw_data.groupby("SubjectID")["researchdate"]
        .nunique()
        .rename("activity_days")
        .reset_index()
    )
    df = df.merge(activity, on="SubjectID", how="left")
    df["persistence"] = df["deviation"] * np.log1p(df["activity_days"])
    return df


def add_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for feature in SCORE_WEIGHTS:
        df[f"{feature}_rank"] = df[feature].rank(pct=True)

    df["score"] = sum(
        weight * df[f"{feature}_rank"]
        for feature, weight in SCORE_WEIGHTS.items()
    )
    return df


def statistical_gate(df: pd.DataFrame) -> pd.Series:
    """Первичный фильтр: робастные правила на уровне бренда-дня."""
    base = (df["unique_users"] >= 2) & (df["count_rows"] >= 2)

    normal_day = (
        base
        & ~df["is_event"]
        & (df["robust_z"] > HAMPEL_K)
        & (df["deviation"] > DEVIATION_MIN)
    )
    event_day = (
        base
        & df["is_event"]
        & (df["robust_z"] > HAMPEL_K_EVENT)
        & (df["deviation"] > DEVIATION_MIN_EVENT)
        & (df["share"] > SHARE_MIN_EVENT)
    )
    return normal_day | event_day


def composite_confirmation(df: pd.DataFrame) -> pd.Series:
    """Подтверждение: экстремальность по составному score."""
    return df["score"] > SCORE_CONFIRM


def detect_anomalies(agg_df: pd.DataFrame) -> pd.DataFrame:
    df = agg_df.copy()
    df["threshold"] = np.where(
        df["is_event"],
        (
            f"robust_z>{HAMPEL_K_EVENT};deviation>{DEVIATION_MIN_EVENT};"
            f"share>{SHARE_MIN_EVENT};score>{SCORE_CONFIRM}"
        ),
        f"robust_z>{HAMPEL_K};deviation>{DEVIATION_MIN};score>{SCORE_CONFIRM}",
    )

    gate = statistical_gate(df)
    confirm = composite_confirmation(df)
    # Подтверждение score обязательно: отсекает ложные срабатывания при MAD→0
    df["is_anomaly"] = gate & confirm

    df["reason"] = (
        "daily_ots="
        + df["daily_ots"].round(3).astype(str)
        + "; share="
        + df["share"].round(4).astype(str)
        + "; deviation="
        + df["deviation"].round(3).astype(str)
        + "; robust_z="
        + df["robust_z"].round(3).astype(str)
        + "; score="
        + df["score"].round(4).astype(str)
    )
    return df


def apply_cascade_removal(
    raw_df: pd.DataFrame, anomaly_pairs: pd.DataFrame
) -> pd.DataFrame:
    cleaned = raw_df.merge(
        anomaly_pairs.assign(is_bad_day=True),
        on=["SubjectID", "researchdate"],
        how="left",
    )
    cleaned["is_bad_day"] = cleaned["is_bad_day"].eq(True)
    cleaned["Weight"] = np.where(cleaned["is_bad_day"], 0.0, cleaned["Weight"])
    return cleaned.drop(columns=["is_bad_day"])


def compute_daily_ots(raw_df: pd.DataFrame) -> pd.Series:
    """Суммарный OTS по дням: Weight × count_rows на уровне респондент–бренд–день."""
    agg = (
        raw_df.groupby(
            ["SubjectID", "researchdate", "BrandID", "CategoryDelivery"],
            as_index=False,
        )
        .agg(count_rows=("QueryText", "size"), Weight=("Weight", "first"))
    )
    agg["daily_ots"] = agg["count_rows"] * agg["Weight"]
    return agg.groupby("researchdate")["daily_ots"].sum()


def compute_ots_by_column(raw_df: pd.DataFrame, col: str) -> pd.Series:
    """Суммарный daily_ots по значениям столбца col."""
    if col not in raw_df.columns:
        return pd.Series(dtype=float)
    keys = ["SubjectID", "researchdate", "BrandID", "CategoryDelivery"]
    if col not in keys:
        keys.append(col)
    agg = (
        raw_df.groupby(keys, as_index=False)
        .agg(count_rows=("QueryText", "size"), Weight=("Weight", "first"))
    )
    agg["daily_ots"] = agg["count_rows"] * agg["Weight"]
    return agg.groupby(col)["daily_ots"].sum()


def compute_brand_day_peaks(raw_df: pd.DataFrame) -> pd.Series:
    agg = (
        raw_df.groupby(
            ["SubjectID", "researchdate", "BrandID", "CategoryDelivery"],
            as_index=False,
        )
        .agg(count_rows=("QueryText", "size"), Weight=("Weight", "first"))
    )
    agg["daily_ots"] = agg["count_rows"] * agg["Weight"]
    return agg.groupby(["researchdate", "BrandID"])["daily_ots"].sum()


def plot_before_after_feature(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    col: str,
    out_path: Path,
) -> None:
    if col not in df_before.columns:
        return
    before = compute_ots_by_column(df_before, col)
    after = compute_ots_by_column(df_after, col)
    cmp_df = pd.concat([before.rename("before"), after.rename("after")], axis=1).fillna(0)
    cmp_df["pct"] = np.where(
        cmp_df["before"] > 0,
        (cmp_df["after"] / cmp_df["before"] - 1) * 100,
        0,
    )
    plt.figure(figsize=(12, 6))
    plt.bar(cmp_df.index.astype(str), cmp_df["pct"])
    plt.xticks(rotation=70, ha="right")
    plt.title(f"{col}: изменение OTS, %")
    plt.ylabel("Change, %")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_querytext_example(
    df_before: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    out_path: Path,
) -> None:
    if anomaly_pairs.empty:
        return
    row = anomaly_pairs.iloc[0]
    cols = [
        c
        for c in [
            "SubjectID",
            "researchdate",
            "BrandID",
            "Brand",
            "CategoryDelivery",
            "QueryText",
            "Weight",
        ]
        if c in df_before.columns
    ]
    sample = df_before[
        (df_before["SubjectID"] == row["SubjectID"])
        & (df_before["researchdate"] == row["researchdate"])
    ][cols]
    sample.to_csv(out_path, index=False)


def plot_brand_before_after(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    brand_id: str,
    out_path: Path,
) -> None:
    def brand_daily_ots(frame: pd.DataFrame) -> pd.Series:
        agg = (
            frame[frame["BrandID"] == brand_id]
            .groupby(["SubjectID", "researchdate"], as_index=False)
            .agg(count_rows=("QueryText", "size"), Weight=("Weight", "first"))
        )
        agg["daily_ots"] = agg["count_rows"] * agg["Weight"]
        return agg.groupby("researchdate")["daily_ots"].sum()

    before = brand_daily_ots(df_before)
    after = brand_daily_ots(df_after)
    cmp_df = pd.concat([before.rename("before"), after.rename("after")], axis=1).fillna(0)

    plt.figure(figsize=(12, 5))
    plt.plot(cmp_df.index, cmp_df["before"], label="before")
    plt.plot(cmp_df.index, cmp_df["after"], label="after")
    plt.title(f"Brand {brand_id}: OTS по дням")
    plt.xlabel("researchdate")
    plt.ylabel("OTS")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_extra_analytics(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    anomaly_pairs: pd.DataFrame,
    reasons: pd.DataFrame,
    plots_dir: Path,
    output_dir: Path,
) -> list[Path]:
    created: list[Path] = []

    for col in ["Пол", "Возраст", "Регион", "Федеральный_округ"]:
        out = plots_dir / f"demo_{col}.png"
        plot_before_after_feature(df_before, df_after, col, out)
        if out.exists():
            created.append(out)

    for col in ["ResourceName", "ResourceType", "Platform", "UseType"]:
        out = plots_dir / f"resource_{col}.png"
        plot_before_after_feature(df_before, df_after, col, out)
        if out.exists():
            created.append(out)

    for col in ["CategoryDelivery", "Category1", "Category2", "Category3"]:
        out = plots_dir / f"cat_{col}.png"
        plot_before_after_feature(df_before, df_after, col, out)
        if out.exists():
            created.append(out)

    query_path = output_dir / "querytext_example.csv"
    save_querytext_example(df_before, anomaly_pairs, query_path)
    if query_path.exists():
        created.append(query_path)

    if not reasons.empty:
        brand_id = reasons.iloc[0]["BrandID"]
        out = plots_dir / f"brand_{brand_id}.png"
        plot_brand_before_after(df_before, df_after, brand_id, out)
        if out.exists():
            created.append(out)

    return created


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_folder = resolve_input_folder(base_dir)
    output_dir = base_dir / "output"
    plots_dir = output_dir / "plots"
    os.makedirs(plots_dir, exist_ok=True)

    print(f"Шаг 1. Загрузка данных из {input_folder} ...")
    df_raw = load_raw_data(input_folder)
    print(f"  Строк для анализа: {len(df_raw):,}")

    print("Шаг 2. Агрегация и признаки ...")
    agg_df = build_features(df_raw)
    agg_df = add_share(agg_df)
    agg_df = add_deviation(agg_df)
    agg_df = add_robust_z(agg_df)
    agg_df = add_event_days(agg_df)
    agg_df = add_persistence(agg_df, df_raw)
    agg_df = add_score(agg_df)

    print("Шаг 3. Детекция аномалий (Hampel + composite score) ...")
    agg_df = detect_anomalies(agg_df)

    anomaly_pairs = (
        agg_df.loc[agg_df["is_anomaly"], ["SubjectID", "researchdate"]]
        .drop_duplicates()
        .sort_values(["researchdate", "SubjectID"])
    )
    anomaly_pairs.to_csv(output_dir / "anomalies.csv", index=False)

    reasons = agg_df.loc[
        agg_df["is_anomaly"],
        [
            "SubjectID",
            "researchdate",
            "BrandID",
            "Brand",
            "CategoryDelivery",
            "daily_ots",
            "score",
            "threshold",
            "reason",
        ],
    ].copy()
    reasons.to_csv(output_dir / "anomaly_reasons.csv", index=False)

    print("Шаг 4. Каскадное удаление (SubjectID + researchdate) ...")
    df_cleaned = apply_cascade_removal(df_raw, anomaly_pairs)

    print("Шаг 5. Обязательные графики (п. 8.1) ...")
    before_daily = compute_daily_ots(df_raw)
    after_daily = compute_daily_ots(df_cleaned)
    daily_cmp = pd.concat(
        [before_daily.rename("before"), after_daily.rename("after")], axis=1
    ).fillna(0)

    plt.figure(figsize=(12, 5))
    plt.plot(daily_cmp.index, daily_cmp["before"], label="before")
    plt.plot(daily_cmp.index, daily_cmp["after"], label="after")
    plt.title("Total OTS before/after")
    plt.xlabel("researchdate")
    plt.ylabel("OTS")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "total_ots_before_after.png", dpi=150)
    plt.close()

    cat_before = compute_ots_by_column(df_raw, "CategoryDelivery")
    cat_after = compute_ots_by_column(df_cleaned, "CategoryDelivery")
    cat_cmp = pd.concat(
        [cat_before.rename("before"), cat_after.rename("after")], axis=1
    ).fillna(0)
    cat_cmp["pct_change"] = np.where(
        cat_cmp["before"] > 0,
        (cat_cmp["after"] / cat_cmp["before"] - 1) * 100,
        0,
    )
    cat_cmp = cat_cmp.sort_values("pct_change")

    plt.figure(figsize=(12, 6))
    plt.bar(cat_cmp.index.astype(str), cat_cmp["pct_change"])
    plt.xticks(rotation=70, ha="right")
    plt.title("Category OTS change (%)")
    plt.xlabel("CategoryDelivery")
    plt.ylabel("Change, %")
    plt.tight_layout()
    plt.savefig(plots_dir / "category_ots_change.png", dpi=150)
    plt.close()

    daily_anom = anomaly_pairs.groupby("researchdate")["SubjectID"].nunique().sort_index()
    plt.figure(figsize=(12, 5))
    plt.bar(daily_anom.index.astype(str), daily_anom.values)
    plt.xticks(rotation=70, ha="right")
    plt.title("Daily anomaly count")
    plt.xlabel("researchdate")
    plt.ylabel("Unique anomalous respondents")
    plt.tight_layout()
    plt.savefig(plots_dir / "daily_anomaly_count.png", dpi=150)
    plt.close()

    created_files = [
        output_dir / "anomalies.csv",
        output_dir / "anomaly_reasons.csv",
        plots_dir / "total_ots_before_after.png",
        plots_dir / "category_ots_change.png",
        plots_dir / "daily_anomaly_count.png",
    ]

    if RUN_EXTRA_ANALYTICS:
        print("Шаг 6. Дополнительная аналитика (п. 8.2) ...")
        created_files.extend(
            run_extra_analytics(
                df_raw, df_cleaned, anomaly_pairs, reasons, plots_dir, output_dir
            )
        )
    else:
        save_querytext_example(
            df_raw, anomaly_pairs, output_dir / "querytext_example.csv"
        )
        created_files.append(output_dir / "querytext_example.csv")

    print("\n" + "=" * 50)
    print("ФИНАЛЬНЫЕ МЕТРИКИ")
    old_users = df_raw["SubjectID"].nunique()
    new_users = df_cleaned.loc[df_cleaned["Weight"] > 0, "SubjectID"].nunique()
    print(f"1. Доля удалённых респондентов: {(old_users - new_users) / old_users:.4%}")

    ots_before = compute_daily_ots(df_raw).sum()
    ots_after = compute_daily_ots(df_cleaned).sum()
    print(f"2. Потеря суммарного OTS: {(ots_before - ots_after) / ots_before:.4%}")

    peaks_before = compute_brand_day_peaks(df_raw)
    peaks_after = compute_brand_day_peaks(df_cleaned)
    peak_old = peaks_before.max()
    peak_new = peaks_after.max()
    print(f"3. Снижение экстремального пика (бренд–день): {(peak_old - peak_new) / peak_old:.2%}")
    print(f"   - Пик ДО:  {peak_old:,.0f}")
    print(f"   - Пик ПОСЛЕ: {peak_new:,.0f}")
    print(f"4. Пар (SubjectID, день) в anomalies.csv: {len(anomaly_pairs):,}")
    print(f"5. Уникальных аномальных респондентов: {anomaly_pairs['SubjectID'].nunique():,} "
          f"({anomaly_pairs['SubjectID'].nunique() / old_users:.4%} от всех)")

    print("\nСОЗДАННЫЕ ФАЙЛЫ:")
    for path in created_files:
        if path.exists():
            print(f"  [OK] {path.relative_to(base_dir)}")


if __name__ == "__main__":
    main()
