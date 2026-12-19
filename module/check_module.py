"""Самопроверка прототипа и сравнение с отчётом эксперимента 05."""

from __future__ import annotations

import importlib.metadata
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from risk_model import (
    CUTOFFS,
    DEMOGRAPHIC_FEATURES,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURES,
    KEY_COLUMNS,
    PRIMARY_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_YEAR,
    TRAIN_YEAR,
    explain,
    find_project_root,
    score,
    top_n,
    train_all,
    _prepare_features,
)


EXPECTED_AUC = {2: 0.863, 4: 0.867, 6: 0.859, 8: 0.849, 12: 0.869}
EXPECTED_AP = {2: 0.193, 4: 0.250, 6: 0.273, 8: 0.282, 12: 0.320}
EXPECTED_PRECISION_AT_20 = {
    2: 0.204,
    4: 0.346,
    6: 0.388,
    8: 0.396,
    12: 0.373,
}
TOLERANCE = 0.005
CONTROL_TOLERANCE = 0.002


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "не установлен"


def _markdown_table(frame: pd.DataFrame, float_digits: int = 6) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                text = "—"
            elif isinstance(value, (float, np.floating)):
                text = ("{:.%df}" % float_digits).format(value)
            else:
                text = str(value)
            values.append(text.replace("|", r"\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _top_n_metrics(
    test: pd.DataFrame, scored: pd.DataFrame, n: int = 20
) -> Tuple[float, float, float, float]:
    selected = top_n(scored, n).merge(
        test.loc[:, [*KEY_COLUMNS, TARGET_COLUMN]],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    positives = int(test[TARGET_COLUMN].sum())
    true_positives = int(selected[TARGET_COLUMN].sum())
    precision = (
        true_positives / len(selected) if len(selected) else float("nan")
    )
    coverage = (
        true_positives / positives if positives else float("nan")
    )
    prevalence = float(test[TARGET_COLUMN].mean())
    lift = precision / prevalence if prevalence else float("nan")
    return precision, coverage, lift, prevalence


def _group_metrics(
    test: pd.DataFrame, scored: pd.DataFrame, n: int = 20
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for (module, presentation), group in test.groupby(
        ["code_module", "code_presentation"], sort=True
    ):
        group_scores = scored.loc[
            scored["code_module"].eq(module)
            & scored["code_presentation"].eq(presentation)
        ]
        selected = top_n(group_scores, n).merge(
            group.loc[:, [*KEY_COLUMNS, TARGET_COLUMN]],
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        positives = int(group[TARGET_COLUMN].sum())
        hits = int(selected[TARGET_COLUMN].sum())
        rows.append(
            {
                "cutoff_week": int(group["cutoff_week"].iloc[0]),
                "code_module": module,
                "code_presentation": presentation,
                "observations": len(group),
                "selected": len(selected),
                "positive": positives,
                "precision_at_20": (
                    hits / len(selected) if len(selected) else float("nan")
                ),
                "coverage": hits / positives if positives else float("nan"),
            }
        )
    return rows


def _score_with_model(model, frame: pd.DataFrame) -> pd.DataFrame:
    features = _prepare_features(frame)
    positive_index = int(
        np.flatnonzero(model.named_steps["classifier"].classes_ == 1)[0]
    )
    probabilities = model.predict_proba(features)[:, positive_index]
    scored = frame.loc[:, list(KEY_COLUMNS)].copy()
    scored["risk"] = probabilities
    return scored


def _used_features(model) -> set:
    used_columns = set()
    for _name, _transformer, columns, *_rest in (
        model.named_steps["preprocessor"].transformers_
    ):
        if _transformer == "drop":
            continue
        used_columns.update(columns)
    return used_columns


def _check_features_and_explanation(
    model, test: pd.DataFrame, expected_features: Tuple[str, ...]
) -> Tuple[bool, bool, bool, bool]:
    used_columns = _used_features(model)
    no_leakage = (
        not used_columns.intersection(FORBIDDEN_FEATURES)
        and used_columns == set(expected_features)
        and not used_columns.intersection(DEMOGRAPHIC_FEATURES)
    )

    sample = test.iloc[[0]].copy()
    with_target = score(test, int(sample["cutoff_week"].iloc[0]))
    without_target = score(
        test.drop(columns=[TARGET_COLUMN]), int(sample["cutoff_week"].iloc[0])
    )
    pd.testing.assert_frame_equal(with_target, without_target, check_exact=True)
    score_ignores_target = (
        TARGET_COLUMN not in with_target.columns
        and with_target.equals(without_target)
    )

    explanation = explain(model, sample, top=5)
    explanation_features_valid = (
        set(explanation["contributions"]["feature"]) == set(expected_features)
    )
    reconstructed_logit = explanation["intercept"] + float(
        explanation["contributions"]["contribution"].sum()
    )
    decision = float(
        model.decision_function(
            _prepare_features(sample)
        )[0]
    )
    explanation_matches = (
        abs(reconstructed_logit - decision) <= 1e-6
        and abs(explanation["logit"] - decision) <= 1e-6
    )
    return (
        no_leakage,
        score_ignores_target,
        explanation_matches,
        explanation_features_valid,
    )


def main() -> None:
    root = find_project_root(Path(__file__))
    data_path = root / "data" / "processed" / "silence_C_dataset.csv"
    if not data_path.is_file():
        raise FileNotFoundError("Не найден датасет: {}.".format(data_path))
    data = pd.read_csv(data_path)

    required = [
        *KEY_COLUMNS,
        "cutoff_week",
        "code_presentation",
        TARGET_COLUMN,
        *FEATURE_COLUMNS,
    ]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(
            "В silence_C_dataset.csv отсутствуют столбцы: {}.".format(
                ", ".join(missing)
            )
        )
    duplicate_units = int(
        data.duplicated([*KEY_COLUMNS, "cutoff_week"]).sum()
    )
    if duplicate_units:
        raise AssertionError(
            "В silence_C_dataset.csv {} повторяющихся единиц наблюдения."
            .format(duplicate_units)
        )
    if set(FEATURE_COLUMNS).intersection(FORBIDDEN_FEATURES):
        raise AssertionError("В FEATURES есть запрещённый столбец.")

    started = time.perf_counter()
    models = train_all(data)
    main_training_seconds = time.perf_counter() - started
    started = time.perf_counter()
    demo_models = train_all(
        data,
        feature_columns=FEATURE_COLUMNS,
        model_suffix="_demo",
    )
    demo_training_seconds = time.perf_counter() - started

    metric_rows: List[Dict[str, object]] = []
    demo_rows: List[Dict[str, object]] = []
    group_rows: List[Dict[str, object]] = []
    check_rows: List[Dict[str, object]] = []
    training = data.loc[
        data["code_presentation"]
        .astype(str)
        .str.startswith(TRAIN_YEAR)
    ]
    week_two_training = training.loc[training["cutoff_week"].eq(2)]
    correlation_pairs = [
        ("active_days", "active_days_last_14_days"),
        ("active_days", "number_of_inactive_days_before_cutoff"),
    ]
    correlation_rows = []
    for left, right in correlation_pairs:
        paired = week_two_training.loc[:, [left, right]].dropna()
        correlation_rows.append(
            {
                "cutoff_week": 2,
                "признак 1": left,
                "признак 2": right,
                "n": len(paired),
                "корреляция Пирсона": (
                    float(paired[left].corr(paired[right]))
                    if len(paired) > 1
                    else float("nan")
                ),
            }
        )

    for cutoff_week in CUTOFFS:
        test = data.loc[
            data["cutoff_week"].eq(cutoff_week)
            & data["code_presentation"]
            .astype(str)
            .str.startswith(TEST_YEAR)
        ].copy()
        if test.empty:
            raise ValueError(
                "Нет проверочных строк для среза {} и года {}.".format(
                    cutoff_week, TEST_YEAR
                )
            )
        scored = score(test, cutoff_week)
        evaluated = scored.merge(
            test.loc[:, [*KEY_COLUMNS, TARGET_COLUMN]],
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        auc = float(roc_auc_score(evaluated[TARGET_COLUMN], evaluated["risk"]))
        average_precision = float(
            average_precision_score(evaluated[TARGET_COLUMN], evaluated["risk"])
        )
        precision, coverage, lift, prevalence = _top_n_metrics(
            test, scored, n=20
        )
        demo_scored = _score_with_model(demo_models[cutoff_week], test)
        demo_evaluated = demo_scored.merge(
            test.loc[:, [*KEY_COLUMNS, TARGET_COLUMN]],
            on=list(KEY_COLUMNS),
            how="left",
            validate="one_to_one",
        )
        demo_auc = float(
            roc_auc_score(demo_evaluated[TARGET_COLUMN], demo_evaluated["risk"])
        )
        demo_average_precision = float(
            average_precision_score(
                demo_evaluated[TARGET_COLUMN], demo_evaluated["risk"]
            )
        )
        demo_precision, _demo_coverage, _demo_lift, _demo_prevalence = (
            _top_n_metrics(test, demo_scored, n=20)
        )
        demo_features_valid = (
            _used_features(demo_models[cutoff_week]) == set(FEATURE_COLUMNS)
        )
        auc_match = abs(auc - EXPECTED_AUC[cutoff_week]) <= TOLERANCE
        demo_matches_experiment = (
            demo_features_valid
            and abs(demo_auc - EXPECTED_AUC[cutoff_week]) <= CONTROL_TOLERANCE
            and abs(demo_average_precision - EXPECTED_AP[cutoff_week])
            <= CONTROL_TOLERANCE
            and abs(
                demo_precision - EXPECTED_PRECISION_AT_20[cutoff_week]
            )
            <= CONTROL_TOLERANCE
        )
        (
            no_leakage,
            score_ignores_target,
            explanation_matches,
            explanation_features_valid,
        ) = (
            _check_features_and_explanation(
                models[cutoff_week], test, PRIMARY_FEATURE_COLUMNS
            )
        )
        demo_rows.append(
            {
                "cutoff_week": cutoff_week,
                "AUC, experiment 05": EXPECTED_AUC[cutoff_week],
                "AUC, demo-модель": demo_auc,
                "разность AUC": demo_auc - EXPECTED_AUC[cutoff_week],
                "PR-AUC, experiment 05": EXPECTED_AP[cutoff_week],
                "PR-AUC, demo-модель": demo_average_precision,
                "precision@20, experiment 05": EXPECTED_PRECISION_AT_20[
                    cutoff_week
                ],
                "precision@20, demo-модель": demo_precision,
            }
        )
        check_rows.append(
            (
                "week {}: demo model reproduces experiment 05".format(
                    cutoff_week
                ),
                demo_matches_experiment,
            )
        )
        check_rows.append(
            (
                "week {}: demo model uses full feature set".format(cutoff_week),
                demo_features_valid,
            )
        )
        check_rows.append(
            (
                "week {}: primary AUC within 0.005 of experiment 05".format(
                    cutoff_week
                ),
                auc_match,
            )
        )
        metric_rows.append(
            {
                "cutoff_week": cutoff_week,
                "n_train": int(
                    (
                        data["cutoff_week"].eq(cutoff_week)
                        & data["code_presentation"]
                        .astype(str)
                        .str.startswith(TRAIN_YEAR)
                    ).sum()
                ),
                "n_test": len(test),
                "positive_test": int(test[TARGET_COLUMN].sum()),
                "auc_expected": EXPECTED_AUC[cutoff_week],
                "auc_actual": auc,
                "auc_delta": auc - EXPECTED_AUC[cutoff_week],
                "auc_status": "PASS" if auc_match else "РАСХОЖДЕНИЕ",
                "ap_expected": EXPECTED_AP[cutoff_week],
                "ap_actual": average_precision,
                "ap_delta": average_precision - EXPECTED_AP[cutoff_week],
                "precision_at_20_expected": EXPECTED_PRECISION_AT_20[
                    cutoff_week
                ],
                "precision_at_20_actual": precision,
                "precision_at_20_delta": (
                    precision - EXPECTED_PRECISION_AT_20[cutoff_week]
                ),
                "demo_auc": demo_auc,
                "demo_ap": demo_average_precision,
                "demo_precision_at_20": demo_precision,
                "coverage": coverage,
                "lift": lift,
                "prevalence": prevalence,
                "training_seconds": float(models[cutoff_week].risk_fit_seconds_),
                "no_forbidden_features": no_leakage,
                "score_ignores_target": score_ignores_target,
                "explanation_reconstructs_logit": explanation_matches,
                "explanation_uses_primary_features": explanation_features_valid,
            }
        )
        group_rows.extend(_group_metrics(test, scored, n=20))
        check_rows.extend(
            [
                (
                    "week {}: forbidden feature check".format(cutoff_week),
                    no_leakage,
                ),
                (
                    "week {}: score ignores target".format(cutoff_week),
                    score_ignores_target,
                ),
                (
                    "week {}: explanation reconstructs logit".format(
                        cutoff_week
                    ),
                    explanation_matches,
                ),
                (
                    "week {}: explanation excludes demographics".format(
                        cutoff_week
                    ),
                    explanation_features_valid,
                ),
            ]
        )

    metrics_frame = pd.DataFrame(metric_rows)
    demo_frame = pd.DataFrame(demo_rows)
    groups_frame = pd.DataFrame(group_rows)
    checks_frame = pd.DataFrame(
        [
            {"check": "no duplicate observation units", "status": "PASS"},
            {
                "check": "no forbidden model features",
                "status": (
                    "PASS"
                    if metrics_frame["no_forbidden_features"].all()
                    else "FAIL"
                ),
            },
            {
                "check": "primary models exclude all five demographic features",
                "status": (
                    "PASS"
                    if all(
                        not _used_features(models[cutoff]).intersection(
                            DEMOGRAPHIC_FEATURES
                        )
                        for cutoff in CUTOFFS
                    )
                    else "FAIL"
                ),
            },
            {
                "check": "score does not use target",
                "status": (
                    "PASS"
                    if metrics_frame["score_ignores_target"].all()
                    else "FAIL"
                ),
            },
            {
                "check": "explain reconstructs decision_function within 1e-6",
                "status": (
                    "PASS"
                    if metrics_frame["explanation_reconstructs_logit"].all()
                    else "FAIL"
                ),
            },
            {
                "check": "explain uses only primary features",
                "status": (
                    "PASS"
                    if metrics_frame[
                        "explanation_uses_primary_features"
                    ].all()
                    else "FAIL"
                ),
            },
        ]
        + [
            {
                "check": description,
                "status": "PASS" if passed else "FAIL",
            }
            for description, passed in check_rows
        ]
    )

    versions = {
        "Python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": _package_version("scikit-learn"),
        "streamlit": _package_version("streamlit"),
    }
    metric_columns = [
        "cutoff_week",
        "n_train",
        "n_test",
        "positive_test",
        "auc_expected",
        "auc_actual",
        "auc_delta",
        "auc_status",
        "ap_expected",
        "ap_actual",
        "ap_delta",
        "precision_at_20_expected",
        "precision_at_20_actual",
        "precision_at_20_delta",
        "demo_auc",
        "demo_ap",
        "demo_precision_at_20",
        "coverage",
        "lift",
        "training_seconds",
    ]
    report_lines = [
        "# Самопроверка модуля раннего предупреждения OULAD",
        "",
        "Датасет: `data/processed/silence_C_dataset.csv`; обучение: "
        "code_presentation начинается с 2013; проверка: 2014; "
        "положительный класс: Silence (`target=1`).",
        "",
        "Параметры фиксированы: LogisticRegression(C=0.1, "
        "class_weight=balanced, max_iter=2000, random_state=42). "
        "Гиперпараметры по 2014 не подбирались.",
        "",
        "Признаки основной модели: {}".format(
            ", ".join(
                "`{}`".format(feature) for feature in PRIMARY_FEATURE_COLUMNS
            )
        ),
        "",
        "Основные модели сохранены как `model_week{k}.joblib` без "
        "демографических признаков. Полные контрольные модели с суффиксом "
        "`_demo.joblib` используются только этим скриптом для сверки с "
        "экспериментом 05.",
        "",
        "## Метрики и сравнение с experiment_report.md",
        "",
        _markdown_table(metrics_frame.loc[:, metric_columns]),
        "",
        "AUC основной модели сравнивается с эталоном experiment 05 с "
        "допуском {:.3f}. PR-AUC и precision@20 приведены для сопоставления; "
        "разности для precision@20 рассчитаны относительно эталона."
        .format(TOLERANCE),
        "",
        "## Precision@20 по курс-запускам",
        "",
        _markdown_table(groups_frame),
        "",
        "Precision@20 — доля Silence среди выбранных top-20 для каждого "
        "курс-запуска; охват — доля всех Silence этого запуска, попавшая в "
        "список. Сводные precision, охват и lift рассчитаны по объединению "
        "top-20 списков.",
        "",
        "## Контрольные модели с демографическими признаками",
        "",
        "Эти модели сохранены с суффиксом `_demo.joblib`, не используются "
        "приложением и нужны только для подтверждения воспроизводимости "
        "первоначального эксперимента 05.",
        "",
        _markdown_table(demo_frame),
        "",
        "Автоматическая сверка контрольной модели с эталонными AUC, PR-AUC "
        "и precision@20 использует допуск {:.3f}.".format(CONTROL_TOLERANCE),
        "",
        "## Корреляции признаков в обучающей выборке, cutoff=2",
        "",
        "Корреляции Пирсона рассчитаны по complete pairs среди наблюдений "
        "2013 года; они приведены для диагностики дублирующейся информации.",
        "",
        _markdown_table(pd.DataFrame(correlation_rows)),
        "",
        "## Автоматические проверки",
        "",
        _markdown_table(checks_frame),
        "",
        "## Время обучения и версии",
        "",
        "Обучение пяти основных моделей: {:.3f} с; пяти контрольных "
        "demo-моделей: {:.3f} с.".format(
            main_training_seconds,
            demo_training_seconds,
        ),
        "",
        _markdown_table(
            pd.DataFrame(
                [
                    {"компонент": name, "версия": version}
                    for name, version in versions.items()
                ]
            ),
            float_digits=6,
        ),
        "",
        "Основные модели: `module/models/model_week{k}.joblib`; контрольные: "
        "`module/models/model_week{k}_demo.joblib`. Источник "
        "`data/processed/` открыт только для чтения.",
        "",
    ]
    report_path = root / "reports" / "module_check.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("Самопроверка завершена. Отчёт:", report_path)
    print("\nМетрики:")
    print(
        metrics_frame.loc[:, metric_columns].to_string(
            index=False, float_format=lambda value: "{:.4f}".format(value)
        )
    )
    print("\nПроверки:")
    print(checks_frame.to_string(index=False))
    print("\nДемографические контрольные модели:")
    print(
        demo_frame.to_string(
            index=False,
            float_format=lambda value: "{:.4f}".format(value),
        )
    )
    print("\nКорреляции cutoff=2:")
    print(pd.DataFrame(correlation_rows).to_string(index=False))
    print("\nВерсии:", versions)
    print(
        "Время обучения: основные модели {:.3f} с; demo-модели {:.3f} с."
        .format(main_training_seconds, demo_training_seconds)
    )


if __name__ == "__main__":
    main()
