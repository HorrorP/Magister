"""Fit and evaluate OULAD models with temporal train/validation/test splits."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42
BOOTSTRAP_RANDOM_STATE = 20261218
BOOTSTRAP_ITERATIONS = 200
CATEGORICAL_FEATURES = [
    "age_band",
    "gender",
    "highest_education",
    "imd_band",
    "disability",
    "code_module",
    "code_presentation",
]
METRIC_NAMES = [
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
]
DATASETS = {
    "official": "official_dataset.csv",
    "silence_C": "silence_C_dataset.csv",
    "silence_A": "silence_A_dataset.csv",
    "silence_B": "silence_B_dataset.csv",
    "official_pre_course_sensitivity": "official_dataset_pre_course_sensitivity.csv",
    "silence_C_pre_course_sensitivity": "silence_C_dataset_pre_course_sensitivity.csv",
    "silence_A_pre_course_sensitivity": "silence_A_dataset_pre_course_sensitivity.csv",
    "silence_B_pre_course_sensitivity": "silence_B_dataset_pre_course_sensitivity.csv",
}


def make_preprocessor(
    categorical: List[str], numeric: List[str], scale_numeric: bool
) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    numeric_pipeline = Pipeline(numeric_steps)
    return ColumnTransformer(
        [
            ("categorical", categorical_pipeline, categorical),
            ("numeric", numeric_pipeline, numeric),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def make_pipeline(
    model_name: str,
    params: Dict[str, object],
    categorical: List[str],
    numeric: List[str],
) -> Pipeline:
    if model_name == "LogisticRegression":
        preprocessor = make_preprocessor(categorical, numeric, True)
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=1500,
            random_state=RANDOM_STATE,
            solver="lbfgs",
            **params,
        )
    elif model_name == "HistGradientBoosting":
        preprocessor = make_preprocessor(categorical, numeric, False)
        classifier = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=False,
            learning_rate=0.1,
            max_leaf_nodes=15,
            random_state=RANDOM_STATE,
            **params,
        )
    else:
        raise ValueError("Unsupported model: {}".format(model_name))
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def candidates(model_name: str) -> List[Dict[str, object]]:
    if model_name == "LogisticRegression":
        return [{"C": 0.1}, {"C": 1.0}]
    return [{"max_iter": 100}, {"max_iter": 200}]


def markdown_table(frame: pd.DataFrame, float_digits: int = 4) -> str:
    headers = [str(column) for column in frame.columns]
    rows = []
    for row in frame.itertuples(index=False, name=None):
        formatted = []
        for value in row:
            if pd.isna(value):
                text = "NA"
            elif isinstance(value, (float, np.floating)):
                text = ("{:.%df}" % float_digits).format(value)
            else:
                text = str(value)
            formatted.append(text.replace("|", r"\|").replace("\n", " "))
        rows.append(formatted)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def score_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    predicted = (probability >= 0.5).astype(int)
    has_both_classes = len(np.unique(y_true if sample_weight is None else y_true[sample_weight > 0])) == 2
    roc = (
        float(roc_auc_score(y_true, probability, sample_weight=sample_weight))
        if has_both_classes
        else float("nan")
    )
    if has_both_classes:
        precision_curve, recall_curve, _ = precision_recall_curve(
            y_true, probability, sample_weight=sample_weight
        )
        pr_area = float(auc(recall_curve, precision_curve))
    else:
        pr_area = float("nan")
    return {
        "roc_auc": roc,
        "pr_auc": pr_area,
        "precision": float(
            precision_score(
                y_true, predicted, sample_weight=sample_weight, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predicted, sample_weight=sample_weight, zero_division=0
            )
        ),
        "f1": float(
            f1_score(y_true, predicted, sample_weight=sample_weight, zero_division=0)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, predicted, sample_weight=sample_weight
            )
        ),
    }


def tune_parameters(
    model_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: List[str],
    categorical: List[str],
    numeric: List[str],
    task: Dict[str, object],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    options = candidates(model_name)
    y_train = train["target"].to_numpy(dtype=int)
    y_validation = validation["target"].to_numpy(dtype=int)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_validation)) < 2:
        return options[0], [
            {
                **task,
                "model": model_name,
                "candidate_params": json.dumps(params, sort_keys=True),
                "validation_pr_auc": np.nan,
                "selected": int(index == 0),
                "validation_status": "skipped: validation/train has one class",
            }
            for index, params in enumerate(options)
        ]

    candidate_rows: List[Dict[str, object]] = []
    scores: List[float] = []
    for params in options:
        pipeline = make_pipeline(model_name, params, categorical, numeric)
        pipeline.fit(train[feature_columns], y_train)
        probability = pipeline.predict_proba(validation[feature_columns])[:, 1]
        result = score_metrics(y_validation, probability)
        scores.append(result["pr_auc"])
        candidate_rows.append(
            {
                **task,
                "model": model_name,
                "candidate_params": json.dumps(params, sort_keys=True),
                "validation_pr_auc": result["pr_auc"],
                "selected": 0,
                "validation_status": "evaluated on 2013B→2013J",
            }
        )
    selected_index = max(
        range(len(scores)),
        key=lambda index: (
            -math.inf if not np.isfinite(scores[index]) else scores[index],
            -index,
        ),
    )
    candidate_rows[selected_index]["selected"] = 1
    return options[selected_index], candidate_rows


def make_grouped_bootstrap(
    y_true: np.ndarray,
    probability: np.ndarray,
    student_ids: np.ndarray,
    random_state: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(random_state)
    group_codes, group_values = pd.factorize(student_ids, sort=False)
    if len(group_values) == 0:
        return {
            "valid_replicates": 0,
            **{
                "{}_lower_95".format(name): np.nan
                for name in METRIC_NAMES
            },
            **{
                "{}_upper_95".format(name): np.nan
                for name in METRIC_NAMES
            },
        }
    values = {name: [] for name in METRIC_NAMES}
    for _ in range(BOOTSTRAP_ITERATIONS):
        counts = np.bincount(
            rng.integers(0, len(group_values), size=len(group_values)),
            minlength=len(group_values),
        )
        weights = counts[group_codes]
        if weights.sum() == 0 or len(np.unique(y_true[weights > 0])) < 2:
            continue
        metrics = score_metrics(y_true, probability, sample_weight=weights)
        for name in METRIC_NAMES:
            if np.isfinite(metrics[name]):
                values[name].append(metrics[name])
    output: Dict[str, object] = {
        "valid_replicates": min(len(values[name]) for name in METRIC_NAMES)
    }
    for name in METRIC_NAMES:
        output["{}_lower_95".format(name)] = (
            float(np.quantile(values[name], 0.025)) if values[name] else np.nan
        )
        output["{}_upper_95".format(name)] = (
            float(np.quantile(values[name], 0.975)) if values[name] else np.nan
        )
    return output


def assert_finite_transforms(
    pipeline: Pipeline,
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
) -> Tuple[bool, bool]:
    preprocessor = pipeline.named_steps["preprocessor"]
    train_transformed = np.asarray(preprocessor.transform(train_x), dtype=float)
    test_transformed = np.asarray(preprocessor.transform(test_x), dtype=float)
    return (
        bool(np.isfinite(train_transformed).all()),
        bool(np.isfinite(test_transformed).all()),
    )


def add_split_count_metrics(
    metrics: pd.DataFrame, split_assignments: pd.DataFrame
) -> pd.DataFrame:
    train_counts = (
        split_assignments.loc[split_assignments["partition"].eq("train")]
        .groupby(["dataset", "cutoff_week", "scenario"])
        .size()
    )
    before_purge = {
        (dataset, cutoff): int(count)
        for (dataset, cutoff, scenario), count in train_counts.items()
        if scenario == "temporal"
    }
    result = metrics.copy()
    result["n_train_temporal_before_purge"] = [
        before_purge[(row.dataset, row.cutoff_week)]
        for row in result.itertuples(index=False)
    ]
    result["purged_train_rows"] = [
        (
            int(before_purge[(row.dataset, row.cutoff_week)] - row.n_train)
            if row.scenario == "temporal_purge"
            else 0
        )
        for row in result.itertuples(index=False)
    ]
    return result


def build_final_report(
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    tuning: pd.DataFrame,
    checks: pd.DataFrame,
) -> None:
    courses = pd.read_csv(ROOT / "data" / "raw" / "courses.csv")
    courses["module_presentation_length"] = pd.to_numeric(
        courses["module_presentation_length"], errors="raise"
    )
    students = pd.read_csv(ROOT / "data" / "raw" / "studentInfo.csv")
    registrations = pd.read_csv(
        ROOT / "data" / "raw" / "studentRegistration.csv", na_values=["?"]
    )
    assessments = pd.read_csv(ROOT / "data" / "raw" / "assessments.csv")
    submissions = pd.read_csv(ROOT / "data" / "raw" / "studentAssessment.csv")
    vle_pages = pd.read_csv(ROOT / "data" / "raw" / "vle.csv")
    for column in ["date_registration", "date_unregistration"]:
        registrations[column] = pd.to_numeric(
            registrations[column], errors="coerce"
        )
    status_dates = students[
        ["id_student", "code_module", "code_presentation", "final_result"]
    ].merge(
        registrations[
            [
                "id_student",
                "code_module",
                "code_presentation",
                "date_registration",
                "date_unregistration",
            ]
        ],
        on=["id_student", "code_module", "code_presentation"],
        how="left",
        validate="one_to_one",
    )
    date_nonwithdrawal = int(
        (
            status_dates["date_unregistration"].notna()
            & status_dates["final_result"].ne("Withdrawn")
        ).sum()
    )
    withdrawal_without_date = int(
        (
            status_dates["date_unregistration"].isna()
            & status_dates["final_result"].eq("Withdrawn")
        ).sum()
    )
    negative_unregistration_dates = int(
        registrations["date_unregistration"].lt(0).sum()
    )
    diagnostics = pd.read_csv(PROCESSED / "vle_deduplication_diagnostics.csv")
    dedup = diagnostics.iloc[0]
    count_text = markdown_table(summary)
    result_text = markdown_table(metrics)
    check_text = markdown_table(checks)
    tuning_summary = (
        tuning.groupby(["model", "validation_status"], dropna=False)
        .size()
        .rename("candidate_rows")
        .reset_index()
    )
    tuning_summary_text = markdown_table(tuning_summary)
    if metrics.empty:
        result_text = "No model runs completed."
    lines = [
        "# Финальная спецификация исследования OULAD",
        "",
        "## 1. Постановка задачи",
        "",
        "Исследование прогнозирует две отдельные цели на уровне student-course-presentation: официальное отчисление в последующие 28 дней и отсутствие зарегистрированных VLE-кликов в последующие 28 дней. Silence — proxy отсутствия записей в журнале, не доказательство отсутствия учебной деятельности.",
        "",
        "## 2. Источник и структура данных",
        "",
        f"Использованы исходные CSV OULAD из `data/raw/`: `courses.csv` — {len(courses)} course-presentation, `studentInfo.csv` — {len(students)} записей, `studentRegistration.csv` — {len(registrations)}, `assessments.csv` — {len(assessments)}, `studentAssessment.csv` — {len(submissions)}, `vle.csv` — {len(vle_pages)} материалов и `studentVle.csv` — {int(dedup['raw_rows'])} строк. В источниках сохраняются исходные значения; обработка выполняется только во временной SQLite и в `data/processed/`.",
        "",
        "## 3. Единица наблюдения",
        "",
        "`id_student × code_module × code_presentation × cutoff_week`. Каждый cutoff обрабатывается отдельно; идентификатор `cutoff_week` сохраняется во всех выборках.",
        "",
        "## 4. Временная схема",
        "",
        f"Для `k ∈ {{2,4,6,8,12}}`: `cutoff_day = 7*k`; признаки используют только события с `0 <= date < cutoff_day`; outcome horizon равен `[cutoff_day, cutoff_day+28)`. Курсы допускаются, если `module_presentation_length >= cutoff_day+27`. У всех {len(courses)} course-presentation минимальная длина — {int(courses['module_presentation_length'].min())} дней, максимальный требуемый последний день — 111; календарных исключений для заданных cutoff нет. Будущие VLE и assessment события не используются в признаках.",
        "",
        "## 5. Целевые переменные и risk sets",
        "",
        "- **Official withdrawal:** `1` для `final_result == Withdrawn` и `date_unregistration ∈ [cutoff_day, cutoff_day+28)`, иначе `0` только для допустимого risk set. Исключаются неизвестная дата регистрации, регистрация после cutoff, withdrawal до cutoff, конфликт/невалидность дат и недостаточная календарная длительность. Withdrawn без даты исключается как Unknown; значения не восстанавливаются.",
        "- **Допущение Official:** пустая дата при non-Withdrawn трактуется как отсутствие зарегистрированного Official event по полевому описанию OULAD. Это правило не подтверждает полноту timestamp и явно требует исследовательского подтверждения.",
        "- **Silence:** `1`, если сумма deduplicated `sum_click` на горизонте равна нулю; `0`, если зарегистрирован хотя бы один клик. Будущие Official withdrawals не цензурируют Silence; два события могут совпасть.",
        "- **Silence populations:** A — все допустимые risk-set наблюдения; B — хотя бы один клик в `[0, cutoff_day)`; C — хотя бы один клик в `[max(0, cutoff_day-14), cutoff_day)`. C является основной популяцией, A/B — sensitivity.",
        "",
        "## 6. Пропуски, конфликты и дедупликация VLE",
        "",
        f"`studentVle.csv`: {int(dedup['raw_rows']):,} исходных строк, {int(dedup['exact_duplicate_rows_removed']):,} точных повторных строк исключены до формирования daily aggregates; получено {int(dedup['unique_exact_rows']):,} уникальных строк. Точное совпадение проверяется по всем шести полям. Одинаковый natural key с разным `sum_click` не схлопывается. Сумма кликов до/после дедупликации: {int(dedup['raw_clicks_including_exact_repeats']):,} / {int(dedup['clicks_after_exact_deduplication']):,}. Сырые CSV не изменялись.",
        "",
        f"В исходных таблицах обнаружено {date_nonwithdrawal} строк с датой unregistration при non-Withdrawn и {withdrawal_without_date} Withdrawn без даты; все они исключаются как конфликт/Unknown. Всего отрицательных `date_unregistration`: {negative_unregistration_dates}; они не размечаются как future event (при валидном статусе событие предшествует cutoff). Неразрешённые строки сохраняются с причинами в `data/processed/excluded_observations.csv`; даты не восстанавливаются. Предкурсовые VLE события агрегируются отдельно и используются только в sensitivity datasets.",
        "",
        "## 7. Признаки",
        "",
        "Подробный feature dictionary, включая source, формулу, временное ограничение и feature sets: [`feature_dictionary.csv`](../data/processed/feature_dictionary.csv). Основной набор включает демографические/регистрационные, VLE, доступные assessment-progress и course-context признаки. Категориальные признаки кодируются внутри train-fold. Признаки `final_result`, `date_unregistration`, future VLE clicks и future scores не передаются модели.",
        "",
        "`mean_score` и `weighted_mean_score` отмечены в dictionary, но не включены в датасеты: OULAD не содержит времени публикации/возврата оценки, поэтому время сдачи не доказывает, что оценка была известна к cutoff. Их включение требует отдельного источника release-time или отдельного подтверждения допустимого допущения.",
        "",
        "## 8. Сформированные выборки",
        "",
        count_text,
        "",
        "CSV datasets: [`official_dataset.csv`](../data/processed/official_dataset.csv), [`silence_C_dataset.csv`](../data/processed/silence_C_dataset.csv), [`silence_A_dataset.csv`](../data/processed/silence_A_dataset.csv), [`silence_B_dataset.csv`](../data/processed/silence_B_dataset.csv); дополнительные `*_pre_course_sensitivity.csv` находятся рядом и содержат два предкурсовых признака. Полная summary таблица — [`dataset_summary.csv`](../data/processed/dataset_summary.csv).",
        "",
        "## 9. Train/test split и временная валидация",
        "",
        "Основной split: train содержит все `code_presentation` за 2013 год, test — все за 2014 год. Temporal+purge сохраняет test и удаляет из train все строки `id_student`, встречающихся в test. Фактические назначения сохранены в [`split_assignments.csv`](../data/processed/split_assignments.csv). Подбор параметров выполняется только по 2013B→2013J; при purged эксперименте train fold дополнительно очищается от student IDs validation/test. Если в fold отсутствует один из классов, tuning пропускается, используются заранее заданные параметры. Test не используется для выбора параметров.",
        "",
        "## 10. Модели и фиксированные параметры",
        "",
        "- Logistic Regression: `solver=lbfgs`, `class_weight=balanced`, `max_iter=1500`, `random_state=42`; числовые признаки median-impute + standardize, категориальные most-frequent-impute + one-hot. Grid: `C ∈ {0.1, 1.0}`.",
        "- HistGradientBoosting: `class_weight=balanced`, `learning_rate=0.1`, `max_leaf_nodes=15`, `early_stopping=False`, `random_state=42`; числовые признаки median-impute, категории one-hot в dense matrix. Grid: `max_iter ∈ {100, 200}`.",
        "- Выбранные параметры сохраняются в [`model_parameters.csv`](../data/processed/model_parameters.csv); обученные pipelines — в [`models/`](../models/).",
        "",
        "## 11. Метрики и результаты обучения",
        "",
        "Threshold для precision/recall/F1/confusion matrix — 0.5. PR-AUC вычисляется trapezoidal area precision-recall; ROC-AUC/PR-AUC остаются undefined, если в test представлен только один класс. Групповой bootstrap по `id_student` использует 200 повторов и `random_state=20261218`; интервалы сохранены в `data/processed/model_confidence_intervals.csv`.",
        "",
        "Cutoff-выборки — отдельные задачи. Один `id_student` может встречаться в нескольких course-presentation; строки объединённых выборок не трактуются как независимые студенты. Bootstrap группирует все строки одного студента внутри соответствующего test-набора.",
        "",
        "Полная таблица model × target/population × cutoff × split:",
        "",
        result_text,
        "",
        "Временная настройка параметров: [`hyperparameter_search.csv`](../data/processed/hyperparameter_search.csv). Confidence intervals: [`model_confidence_intervals.csv`](../data/processed/model_confidence_intervals.csv).",
        "",
        "## 12. Sensitivity experiments",
        "",
        "Сравниваются Silence A/B/C, temporal-only и temporal+purge, а также feature sets с/без предкурсовых VLE агрегатов. Для Silence future Official withdrawal не удаляются. Основной Silence результат интерпретируется по C; A/B показывают чувствительность к определению доступной активности.",
        "",
        "## 13. Ограничения исследования",
        "",
        "- `max_observed_vle_date` на уровне course-presentation подтверждает наличие хотя бы одной записи, но не полноту capture для каждого студента/дня. Отсутствие VLE строки трактуется как ноль зарегистрированных кликов только при допущении exhaustive logging.",
        "- Исходный журнал содержит повторные natural keys с различающимися `sum_click`; они сохранены и агрегируются. Семантика их суммирования следует источнику на уровне дневных взаимодействий, но должна трактоваться с учётом структуры файла.",
        "- Времени публикации оценок в OULAD нет; score-derived признаки исключены из обучающих наборов для предотвращения утечки.",
        "- `module_presentation_length` описан как длительность в днях и стартовый день равен 0; документация не фиксирует endpoint convention. Эмпирически date=N присутствует у всех 22 запусков и date>N не встречается; сохранено условие `length >= last_horizon_day`.",
        "- Повторные студенты могут пересекаться между годами; temporal-only результат включает таких студентов, purge sensitivity исключает их из train.",
        "- Отсутствующие Official timestamps у Withdrawn и 9 конфликтов status/date не разрешаются автоматически.",
        "",
        "## 14. Допущения",
        "",
        "- OULAD description для registration считается основанием трактовать missing date + non-Withdrawn как отсутствие зарегистрированного события, кроме конфликтных/невалидных строк.",
        "- Ноль записанных VLE clicks за горизонт используется как operational Silence label, хотя event-log completeness неизвестна.",
        "- Submission-derived показатели используют только assessment due date и date_submitted до cutoff. Оценки не используются, поскольку их фактическое время доступности неизвестно.",
        "- Missing categorical/numeric inputs импутируются внутри train pipeline; source CSV остаются неизменными.",
        "",
        "## 15. Результаты технических проверок",
        "",
        check_text,
        "",
        "Технические проверки включают exact VLE dedup count, неизменность активных student-days/Silence target при удалении точных повторов, отсутствие duplicate units, leakage fields и non-finite numeric features, train/test temporal ordering и отсутствие student overlap в purge.",
        "",
        "## 16. Подбор параметров",
        "",
        tuning_summary_text,
        "",
        "## 17. Итог",
        "",
        "Технических блокирующих проблем для зафиксированной операционной постановки не обнаружено. Оценки не использованы из-за отсутствия времени публикации; VLE completeness и missing withdrawal timestamps остаются явно описанными ограничениями/допущениями.",
        "",
        "Данные и pipeline сформированы воспроизводимыми скриптами [`03_build_research_datasets.py`](../notebooks/03_build_research_datasets.py) и [`04_train_evaluate.py`](../notebooks/04_train_evaluate.py); версии Python-пакетов зафиксированы в [`requirements.txt`](../requirements.txt). Все итоги выше получены из исходных CSV; неуспешные/неопределимые model runs отмечены статусом в CSV. Метрики не выбирались по test.",
        "",
    ]
    (REPORTS / "FINAL_RESEARCH_SPECIFICATION.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    feature_dictionary = pd.read_csv(PROCESSED / "feature_dictionary.csv")
    available_features = feature_dictionary["feature"].tolist()
    summary = pd.read_csv(PROCESSED / "dataset_summary.csv")
    dataset_frames = {
        name: pd.read_csv(PROCESSED / filename)
        for name, filename in DATASETS.items()
    }
    metrics_rows: List[Dict[str, object]] = []
    tuning_rows: List[Dict[str, object]] = []
    bootstrap_rows: List[Dict[str, object]] = []
    split_rows: List[pd.DataFrame] = []
    check_rows: List[Dict[str, object]] = []
    rng = np.random.default_rng(BOOTSTRAP_RANDOM_STATE)
    model_names = ["LogisticRegression", "HistGradientBoosting"]

    for dataset_name, frame in dataset_frames.items():
        feature_columns = [
            name for name in available_features if name in frame.columns
        ]
        if dataset_name.endswith("_pre_course_sensitivity"):
            expected_extra = {"pre_course_total_clicks", "pre_course_active_days"}
            if not expected_extra.issubset(feature_columns):
                raise AssertionError("Pre-course sensitivity features missing")
        if set(feature_columns) & {
            "final_result",
            "date_unregistration",
            "target",
            "future_clicks",
        }:
            raise AssertionError("Target leakage columns present in {}".format(dataset_name))
        categorical = [name for name in CATEGORICAL_FEATURES if name in feature_columns]
        numeric = [name for name in feature_columns if name not in categorical]
        for cutoff_week in sorted(frame["cutoff_week"].unique()):
            cohort = frame.loc[frame["cutoff_week"].eq(cutoff_week)].copy()
            if cohort.duplicated(["id_student", "code_module", "code_presentation", "cutoff_week"]).any():
                raise AssertionError("Duplicate observation units in {}".format(dataset_name))
            expected_cutoff = 7 * int(cutoff_week)
            if not cohort["cutoff_day"].eq(expected_cutoff).all():
                raise AssertionError("Cutoff window mismatch")
            if not cohort["horizon_end_day_exclusive"].eq(expected_cutoff + 28).all():
                raise AssertionError("Outcome horizon mismatch")
            years = cohort["code_presentation"].str[:4]
            train_all = cohort.loc[years.eq("2013")].copy()
            test = cohort.loc[years.eq("2014")].copy()
            if train_all.empty or test.empty:
                raise AssertionError("2013/2014 temporal split is empty")
            if not train_all["code_presentation"].str.startswith("2013").all():
                raise AssertionError("Unexpected year in train")
            if not test["code_presentation"].str.startswith("2014").all():
                raise AssertionError("Unexpected year in test")
            test_ids = set(test["id_student"].astype(int))
            train_ids_all = set(train_all["id_student"].astype(int))
            overlap_ids = train_ids_all & test_ids
            for scenario in ["temporal", "temporal_purge"]:
                train = train_all.copy()
                if scenario == "temporal_purge":
                    train = train.loc[
                        ~train["id_student"].astype(int).isin(test_ids)
                    ].copy()
                    if set(train["id_student"].astype(int)) & test_ids:
                        raise AssertionError("Student overlap remains after purge")
                split_rows.append(
                    pd.DataFrame(
                        {
                            "dataset": dataset_name,
                            "cutoff_week": int(cutoff_week),
                            "scenario": scenario,
                            "id_student": pd.concat(
                                [
                                    train["id_student"],
                                    test["id_student"],
                                ],
                                ignore_index=True,
                            ).astype(int),
                            "code_module": pd.concat(
                                [train["code_module"], test["code_module"]],
                                ignore_index=True,
                            ),
                            "code_presentation": pd.concat(
                                [
                                    train["code_presentation"],
                                    test["code_presentation"],
                                ],
                                ignore_index=True,
                            ),
                            "partition": (
                                ["train"] * len(train) + ["test"] * len(test)
                            ),
                            "target": pd.concat(
                                [train["target"], test["target"]],
                                ignore_index=True,
                            ).astype(int),
                        }
                    )
                )
                validation_train = train.loc[
                    train["code_presentation"].eq("2013B")
                ].copy()
                validation = train.loc[
                    train["code_presentation"].eq("2013J")
                ].copy()
                validation_ids = set(validation["id_student"].astype(int))
                validation_train = validation_train.loc[
                    ~validation_train["id_student"].astype(int).isin(
                        validation_ids
                    )
                ].copy()
                if scenario == "temporal_purge":
                    validation_train = validation_train.loc[
                        ~validation_train["id_student"].astype(int).isin(test_ids)
                    ].copy()
                task = {
                    "dataset": dataset_name,
                    "cutoff_week": int(cutoff_week),
                    "scenario": scenario,
                }
                for model_name in model_names:
                    params, candidate_rows = tune_parameters(
                        model_name,
                        validation_train,
                        validation,
                        feature_columns,
                        categorical,
                        numeric,
                        task,
                    )
                    tuning_rows.extend(candidate_rows)
                    y_train = train["target"].to_numpy(dtype=int)
                    y_test = test["target"].to_numpy(dtype=int)
                    if len(np.unique(y_train)) < 2:
                        metrics_rows.append(
                            {
                                **task,
                                "model": model_name,
                                "status": "not trained: train contains one class",
                                "selected_params": json.dumps(params, sort_keys=True),
                                "n_train": len(train),
                                "n_train_temporal_before_purge": len(train_all),
                                "purged_train_rows": len(train_all) - len(train),
                                "n_test": len(test),
                                "n_train_positive": int(y_train.sum()),
                                "n_test_positive": int(y_test.sum()),
                            }
                        )
                        continue
                    pipeline = make_pipeline(
                        model_name, params, categorical, numeric
                    )
                    pipeline.fit(train[feature_columns], y_train)
                    train_finite, test_finite = assert_finite_transforms(
                        pipeline,
                        train[feature_columns],
                        test[feature_columns],
                    )
                    if not train_finite or not test_finite:
                        raise AssertionError(
                            "Preprocessing produced non-finite values"
                        )
                    probability = pipeline.predict_proba(
                        test[feature_columns]
                    )[:, 1]
                    evaluated = score_metrics(y_test, probability)
                    confusion = confusion_matrix(
                        y_test, probability >= 0.5, labels=[0, 1]
                    )
                    full_classifier_params = pipeline.named_steps[
                        "classifier"
                    ].get_params()
                    metrics_rows.append(
                        {
                            **task,
                            "model": model_name,
                            "status": "completed",
                            "selected_params": json.dumps(
                                full_classifier_params, sort_keys=True
                            ),
                            "n_train": len(train),
                            "n_train_temporal_before_purge": len(train_all),
                            "purged_train_rows": len(train_all) - len(train),
                            "n_test": len(test),
                            "n_train_positive": int(y_train.sum()),
                            "n_train_negative": int(len(y_train) - y_train.sum()),
                            "n_test_positive": int(y_test.sum()),
                            "n_test_negative": int(len(y_test) - y_test.sum()),
                            "test_prevalence": float(y_test.mean()),
                            "unique_test_students": int(
                                test["id_student"].nunique()
                            ),
                            "cross_year_student_overlap": len(overlap_ids),
                            "roc_auc": evaluated["roc_auc"],
                            "pr_auc": evaluated["pr_auc"],
                            "precision": evaluated["precision"],
                            "recall": evaluated["recall"],
                            "f1": evaluated["f1"],
                            "balanced_accuracy": evaluated[
                                "balanced_accuracy"
                            ],
                            "tn": int(confusion[0, 0]),
                            "fp": int(confusion[0, 1]),
                            "fn": int(confusion[1, 0]),
                            "tp": int(confusion[1, 1]),
                        }
                    )
                    bootstrap = make_grouped_bootstrap(
                        y_test,
                        probability,
                        test["id_student"].to_numpy(),
                        int(rng.integers(0, 2**31 - 1)),
                    )
                    bootstrap_rows.append({**task, "model": model_name, **bootstrap})
                    check_rows.extend(
                        [
                            {
                                **task,
                                "model": model_name,
                                "check": "finite_train_preprocessing",
                                "status": "PASS" if train_finite else "FAIL",
                            },
                            {
                                **task,
                                "model": model_name,
                                "check": "finite_test_preprocessing",
                                "status": "PASS" if test_finite else "FAIL",
                            },
                            {
                                **task,
                                "model": model_name,
                                "check": "purge_no_student_overlap",
                                "status": (
                                    (
                                        "PASS"
                                        if not (
                                        set(train["id_student"].astype(int))
                                        & test_ids
                                        )
                                        else "FAIL"
                                    )
                                    if scenario == "temporal_purge"
                                    else "NOT_APPLICABLE: temporal split allows repeated IDs"
                                ),
                            },
                            {
                                **task,
                                "model": model_name,
                                "check": "target_classes_train_and_test",
                                "status": (
                                    "PASS"
                                    if len(np.unique(y_train)) == 2
                                    and len(np.unique(y_test)) == 2
                                    else "WARN: one class in a split"
                                ),
                            },
                        ]
                    )
                    model_path = (
                        MODELS
                        / dataset_name
                        / "cutoff_{}".format(cutoff_week)
                        / scenario
                    )
                    model_path.mkdir(parents=True, exist_ok=True)
                    joblib.dump(
                        pipeline,
                        model_path / "{}.joblib".format(model_name),
                    )

    metrics = pd.DataFrame(metrics_rows)
    tuning = pd.DataFrame(tuning_rows)
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    checks = pd.DataFrame(check_rows)
    splits = pd.concat(split_rows, ignore_index=True)
    metrics = add_split_count_metrics(metrics, splits)
    splits.to_csv(PROCESSED / "split_assignments.csv", index=False)
    metrics.to_csv(PROCESSED / "model_metrics.csv", index=False)
    tuning.to_csv(PROCESSED / "hyperparameter_search.csv", index=False)
    bootstrap_frame.to_csv(
        PROCESSED / "model_confidence_intervals.csv", index=False
    )
    checks.to_csv(PROCESSED / "model_checks.csv", index=False)
    parameters = metrics[
        ["dataset", "cutoff_week", "scenario", "model", "status", "selected_params"]
    ] if "selected_params" in metrics.columns else pd.DataFrame()
    parameters.to_csv(PROCESSED / "model_parameters.csv", index=False)
    purge_checks = checks.loc[
        checks["check"].eq("purge_no_student_overlap")
        & checks["scenario"].eq("temporal_purge"),
        "status",
    ]
    finite_checks = checks.loc[
        checks["check"].isin(
            ["finite_train_preprocessing", "finite_test_preprocessing"]
        ),
        "status",
    ]
    report_checks = pd.concat(
        [
            pd.read_csv(PROCESSED / "dataset_checks.csv"),
            pd.DataFrame(
                [
                    {
                        "check": "train_test_temporal_order",
                        "status": (
                            "PASS"
                            if splits.loc[
                                splits["partition"].eq("train"),
                                "code_presentation",
                            ].str.startswith("2013").all()
                            and splits.loc[
                                splits["partition"].eq("test"),
                                "code_presentation",
                            ].str.startswith("2014").all()
                            else "FAIL"
                        ),
                    },
                    {
                        "check": "preprocessing_finite",
                        "status": (
                            "PASS"
                            if len(finite_checks) == len(metrics) * 2
                            and finite_checks.eq("PASS").all()
                            else "FAIL"
                        ),
                    },
                    {
                        "check": "purge_student_overlap",
                        "status": (
                            "PASS"
                            if len(purge_checks)
                            == len(DATASETS) * 5 * len(model_names)
                            and purge_checks.eq("PASS").all()
                            else "FAIL"
                        ),
                    },
                    {
                        "check": "all_configured_model_runs_completed",
                        "status": (
                            "PASS"
                            if len(metrics)
                            == len(DATASETS) * 5 * 2 * len(model_names)
                            and metrics["status"].eq("completed").all()
                            else "FAIL"
                        ),
                    },
                    {
                        "check": "all_train_test_splits_contain_both_classes",
                        "status": (
                            "PASS"
                            if checks["check"]
                            .eq("target_classes_train_and_test")
                            .any()
                            and checks.loc[
                                checks["check"].eq("target_classes_train_and_test"),
                                "status",
                            ].eq("PASS").all()
                            else "WARN: inspect model_checks.csv"
                        ),
                    },
                    {
                        "check": "grouped_bootstrap_complete",
                        "status": (
                            "PASS"
                            if len(bootstrap_frame)
                            == len(DATASETS) * 5 * 2 * len(model_names)
                            and bootstrap_frame["valid_replicates"]
                            .ge(BOOTSTRAP_ITERATIONS)
                            .all()
                            else "WARN: inspect confidence-interval output"
                        ),
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    report_checks.to_csv(PROCESSED / "all_pipeline_checks.csv", index=False)
    if report_checks["status"].str.startswith("FAIL").any():
        raise AssertionError("One or more end-to-end checks failed")
    build_final_report(summary, metrics, tuning, report_checks)
    print("Model metrics:")
    print(metrics.to_string(index=False))
    print("Saved models:", sum(1 for _ in MODELS.rglob("*.joblib")))
    print("Checks:", report_checks.to_string(index=False))


if __name__ == "__main__":
    main()
