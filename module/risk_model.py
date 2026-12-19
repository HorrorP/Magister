"""Обучение, ранжирование и объяснение модели риска тишины OULAD."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.special import expit


CUTOFFS = (2, 4, 6, 8, 12)
TRAIN_YEAR = "2013"
TEST_YEAR = "2014"
TARGET_COLUMN = "target"
KEY_COLUMNS = ("id_student", "code_module", "code_presentation")
OBSERVATION_COLUMNS = KEY_COLUMNS + ("cutoff_week",)
FORBIDDEN_FEATURES = {
    "target",
    "cutoff_week",
    "cutoff_day",
    "horizon_end_day_exclusive",
    "id_student",
    "code_presentation",
}

CATEGORICAL_FEATURES = (
    "age_band",
    "gender",
    "highest_education",
    "imd_band",
    "disability",
    "code_module",
)
NUMERIC_FEATURES = (
    "studied_credits",
    "registration_lead_days",
    "module_presentation_length",
    "total_clicks",
    "active_days",
    "active_weeks",
    "mean_clicks_per_active_day",
    "median_clicks_per_active_day",
    "weekly_clicks_mean",
    "number_of_inactive_days_before_cutoff",
    "assessments_available",
    "assessments_submitted",
    "assessments_missed",
    "submission_rate",
    "mean_submission_delay",
    "late_submission_count",
    "clicks_last_7_days",
    "clicks_last_14_days",
    "active_days_last_14_days",
    "clicks_previous_14_days",
    "weekly_clicks_std",
    "weekly_clicks_trend",
    "activity_change",
)
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
DEMOGRAPHIC_FEATURES = (
    "gender",
    "disability",
    "age_band",
    "imd_band",
    "highest_education",
)
PRIMARY_FEATURE_COLUMNS = tuple(
    feature for feature in FEATURE_COLUMNS
    if feature not in DEMOGRAPHIC_FEATURES
)

FEATURE_LABELS = {
    "age_band": "Возрастная группа",
    "gender": "Пол",
    "highest_education": "Наивысшее образование",
    "imd_band": "Индекс депривации (IMD)",
    "disability": "Инвалидность",
    "code_module": "Курс",
    "studied_credits": "Учебные кредиты",
    "registration_lead_days": "Дней от регистрации до среза",
    "module_presentation_length": "Длительность запуска курса",
    "total_clicks": "Клики до среза",
    "active_days": "Активные дни до среза",
    "active_weeks": "Активные недели до среза",
    "mean_clicks_per_active_day": "Среднее кликов за активный день",
    "median_clicks_per_active_day": "Медиана кликов за активный день",
    "weekly_clicks_mean": "Средние клики за неделю",
    "number_of_inactive_days_before_cutoff": "Неактивные дни до среза",
    "assessments_available": "Доступные задания",
    "assessments_submitted": "Сданные задания",
    "assessments_missed": "Пропущенные задания",
    "submission_rate": "Доля сданных заданий",
    "mean_submission_delay": "Средняя задержка сдачи",
    "late_submission_count": "Сдачи с опозданием",
    "clicks_last_7_days": "Клики за последние 7 дней",
    "clicks_last_14_days": "Клики за последние 14 дней",
    "active_days_last_14_days": "Активные дни за последние 14 дней",
    "clicks_previous_14_days": "Клики за предыдущие 14 дней",
    "weekly_clicks_std": "Разброс недельных кликов",
    "weekly_clicks_trend": "Тренд недельных кликов",
    "activity_change": "Изменение активности",
}
VALUE_LABELS = {
    "gender": {"F": "женский", "M": "мужской"},
    "disability": {"Y": "да", "N": "нет"},
}
MISSING_CATEGORY = "__ПРОПУСК__"


def find_project_root(start: Optional[Path] = None) -> Path:
    """Находит корень проекта по наличию data/processed."""
    starts = [Path(start).resolve()] if start is not None else []
    starts.append(Path.cwd().resolve())
    for candidate in starts:
        if candidate.is_file():
            candidate = candidate.parent
        for directory in (candidate, *candidate.parents):
            if (directory / "data" / "processed").is_dir():
                return directory
    raise FileNotFoundError(
        "Не найден корень проекта: ожидается папка data/processed."
    )


def model_path(cutoff_week: int) -> Path:
    """Возвращает путь к сохранённой модели для заданного среза."""
    _validate_cutoff(cutoff_week)
    return find_project_root(Path(__file__)) / "module" / "models" / (
        "model_week{}.joblib".format(cutoff_week)
    )


def _validate_cutoff(cutoff_week: int) -> None:
    if cutoff_week not in CUTOFFS:
        raise ValueError(
            "Недопустимый срез {}. Допустимы: {}.".format(
                cutoff_week, ", ".join(map(str, CUTOFFS))
            )
        )


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(
            "{}: отсутствуют обязательные столбцы: {}.".format(
                context, ", ".join(missing)
            )
        )


def _prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Выбирает только разрешённые признаки и приводит их типы."""
    _require_columns(frame, FEATURE_COLUMNS, "Подготовка признаков")
    prepared = frame.loc[:, FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        prepared[column] = (
            prepared[column].astype("string").fillna(MISSING_CATEGORY).astype(str)
        )
    for column in NUMERIC_FEATURES:
        original = prepared[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        if invalid.any():
            raise ValueError(
                "Числовой признак {!r} содержит {} нечисловых значений.".format(
                    column, int(invalid.sum())
                )
            )
        prepared[column] = converted
    return prepared


def make_model(feature_columns: Sequence[str] = FEATURE_COLUMNS) -> Pipeline:
    """Создаёт заданный Pipeline без подбора параметров."""
    selected = tuple(feature_columns)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Список признаков должен быть непустым и без повторов.")
    unknown = set(selected) - set(FEATURE_COLUMNS)
    if unknown:
        raise ValueError(
            "Неизвестные признаки: {}.".format(", ".join(sorted(unknown)))
        )
    categorical = [
        column for column in CATEGORICAL_FEATURES if column in selected
    ]
    numeric = [column for column in NUMERIC_FEATURES if column in selected]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", encoder, categorical),
        ]
    )
    classifier = LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )
    return Pipeline(
        [("preprocessor", preprocessor), ("classifier", classifier)]
    )


def train_all(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = PRIMARY_FEATURE_COLUMNS,
    model_suffix: str = "",
) -> Dict[int, Pipeline]:
    """Обучает отдельные модели по срезам и сохраняет их в module/models."""
    selected_features = tuple(feature_columns)
    if model_suffix not in ("", "_demo"):
        raise ValueError("Допустимый суффикс модели: пустой или '_demo'.")
    if not selected_features or len(selected_features) != len(set(selected_features)):
        raise ValueError("Список признаков должен быть непустым и без повторов.")
    if set(selected_features) - set(FEATURE_COLUMNS):
        raise ValueError("Список модели содержит неизвестные признаки.")
    _require_columns(
        df,
        (*OBSERVATION_COLUMNS, TARGET_COLUMN, *FEATURE_COLUMNS),
        "Обучающий датасет",
    )
    if FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS):
        raise AssertionError("Запрещённое поле включено в список признаков.")
    if df.duplicated(list(OBSERVATION_COLUMNS)).any():
        raise ValueError("В датасете есть повторяющиеся единицы наблюдения.")

    frame = df.copy()
    frame["cutoff_week"] = pd.to_numeric(
        frame["cutoff_week"], errors="raise"
    ).astype(int)
    frame["year"] = frame["code_presentation"].astype(str).str[:4]
    root = find_project_root(Path(__file__))
    output_dir = root / "module" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    models: Dict[int, Pipeline] = {}
    for cutoff_week in CUTOFFS:
        subset = frame.loc[
            frame["cutoff_week"].eq(cutoff_week)
            & frame["year"].eq(TRAIN_YEAR)
        ].copy()
        if subset.empty:
            raise ValueError(
                "Нет обучающих строк для среза {} и года {}.".format(
                    cutoff_week, TRAIN_YEAR
                )
            )
        labels = pd.to_numeric(subset[TARGET_COLUMN], errors="raise").astype(int)
        if not set(labels.unique()).issubset({0, 1}) or labels.nunique() != 2:
            raise ValueError(
                "Для среза {} в обучении должны присутствовать оба класса 0 и 1."
                .format(cutoff_week)
            )

        features = _prepare_features(subset).loc[:, selected_features]
        model = make_model(selected_features)
        started = time.perf_counter()
        model.fit(features, labels)
        model.risk_fit_seconds_ = time.perf_counter() - started

        transformed_train = model.named_steps["preprocessor"].transform(features)
        means = np.asarray(transformed_train.mean(axis=0)).reshape(-1)
        model.risk_encoded_means_ = means
        model.risk_feature_columns_ = selected_features
        numeric_pipeline = model.named_steps[
            "preprocessor"
        ].named_transformers_["numeric"]
        imputer = numeric_pipeline.named_steps["imputer"]
        scaler = numeric_pipeline.named_steps["scaler"]
        numeric_features = tuple(
            feature for feature in NUMERIC_FEATURES if feature in selected_features
        )
        model.risk_numeric_medians_ = dict(
            zip(numeric_features, imputer.statistics_.astype(float))
        )
        model.risk_numeric_means_ = dict(
            zip(numeric_features, scaler.mean_.astype(float))
        )
        joblib.dump(
            model,
            output_dir
            / "model_week{}{}.joblib".format(cutoff_week, model_suffix),
        )
        models[cutoff_week] = model
    return models


def load_model(cutoff_week: int) -> Pipeline:
    """Загружает сохранённую модель, сообщая явно, если её ещё нет."""
    path = model_path(cutoff_week)
    if not path.is_file():
        raise FileNotFoundError(
            "Модель для недели {} не найдена: {}. "
            "Сначала запустите python module/check_module.py.".format(
                cutoff_week, path
            )
        )
    model = joblib.load(path)
    model_features = getattr(model, "risk_feature_columns_", None)
    if model_features is None:
        raise ValueError(
            "В модели {} отсутствует список использованных признаков."
            .format(path.name)
        )
    if set(model_features).intersection(DEMOGRAPHIC_FEATURES):
        raise ValueError(
            "Основная модель {} содержит демографические признаки."
            .format(path.name)
        )
    return model


def score(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Оценивает строки одного среза; target не требуется и не используется."""
    _validate_cutoff(k)
    _require_columns(df, (*KEY_COLUMNS, "cutoff_week"), "Данные для score")
    frame = df.copy()
    frame["cutoff_week"] = pd.to_numeric(
        frame["cutoff_week"], errors="raise"
    ).astype(int)
    frame = frame.loc[frame["cutoff_week"].eq(k)].copy()
    result_columns = [*KEY_COLUMNS, "risk", "rank"]
    if frame.empty:
        return pd.DataFrame(columns=result_columns)
    if frame.duplicated(list(OBSERVATION_COLUMNS)).any():
        raise ValueError(
            "Для score найдены повторяющиеся единицы наблюдения на срезе {}."
            .format(k)
        )

    model = load_model(k)
    features = _prepare_features(frame)
    classifier = model.named_steps["classifier"]
    if 1 not in classifier.classes_:
        raise ValueError("Сохранённая модель не обучена на положительном классе.")
    positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    probabilities = model.predict_proba(features)[:, positive_index]
    scored = frame.loc[:, KEY_COLUMNS].copy()
    scored["risk"] = probabilities.astype(float)
    scored["_id_sort"] = scored["id_student"].astype(str)
    scored = scored.sort_values(
        ["code_module", "code_presentation", "risk", "_id_sort"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    scored["rank"] = (
        scored.groupby(["code_module", "code_presentation"], sort=False)
        .cumcount()
        .add(1)
        .astype(int)
    )
    return scored.drop(columns="_id_sort").reset_index(drop=True)[result_columns]


def top_n(scored: pd.DataFrame, n: int) -> pd.DataFrame:
    """Возвращает не более n самых рискованных строк на каждый курс-запуск."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n должно быть положительным целым числом.")
    _require_columns(scored, (*KEY_COLUMNS, "risk"), "Ранжированный список")
    if scored.empty:
        return scored.copy()
    ordered = scored.copy()
    ordered["_id_sort"] = ordered["id_student"].astype(str)
    ordered = ordered.sort_values(
        ["code_module", "code_presentation", "risk", "_id_sort"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    result = (
        ordered.groupby(["code_module", "code_presentation"], sort=False)
        .head(n)
        .drop(columns="_id_sort")
        .reset_index(drop=True)
    )
    if "rank" not in result.columns:
        result["rank"] = (
            result.groupby(["code_module", "code_presentation"], sort=False)
            .cumcount()
            .add(1)
            .astype(int)
        )
    return result


def _display_value(feature: str, value: object) -> str:
    if pd.isna(value):
        return "пропуск (медианная импутация)"
    raw = str(value)
    translated = VALUE_LABELS.get(feature, {}).get(raw, raw)
    return translated


def explain(
    model: Pipeline, row_df: pd.DataFrame, top: int = 5
) -> Dict[str, object]:
    """Разлагает логит относительно среднего профиля train на исходные признаки."""
    if len(row_df) != 1:
        raise ValueError("Для explain требуется ровно одна строка.")
    return explain_many(model, row_df, top=top)[0]


def explain_many(
    model: Pipeline, rows_df: pd.DataFrame, top: int = 5
) -> List[Dict[str, object]]:
    """Пакетно объясняет несколько строк одним преобразованием признаков."""
    if not isinstance(top, int) or isinstance(top, bool) or top < 1:
        raise ValueError("top должно быть положительным целым числом.")
    if rows_df.empty:
        return []
    features = _prepare_features(rows_df)
    transformed = model.named_steps["preprocessor"].transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)

    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_[0]
    encoded_means = getattr(model, "risk_encoded_means_", None)
    if encoded_means is None or len(encoded_means) != transformed.shape[1]:
        raise ValueError(
            "В модели нет среднего преобразованных признаков; "
            "переобучите её через train_all()."
        )
    weighted = (transformed - encoded_means) * coefficients
    preprocessor = model.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["categorical"]
    numeric_means = getattr(model, "risk_numeric_means_", None)
    numeric_medians = getattr(model, "risk_numeric_medians_", None)
    if numeric_means is None or numeric_medians is None:
        raise ValueError(
            "В модели нет обучающих средних/медиан; переобучите её через "
            "train_all()."
        )

    model_features = tuple(
        getattr(model, "risk_feature_columns_", FEATURE_COLUMNS)
    )
    numeric_features = tuple(
        feature for feature in NUMERIC_FEATURES if feature in model_features
    )
    categorical_features = tuple(
        feature for feature in CATEGORICAL_FEATURES if feature in model_features
    )
    contribution_values = np.empty(
        (len(rows_df), len(numeric_features) + len(categorical_features)),
        dtype=float,
    )
    numeric_end = len(numeric_features)
    for index, feature in enumerate(numeric_features):
        contribution_values[:, index] = weighted[:, index]

    offset = numeric_end
    for category_index, (feature, categories) in enumerate(
        zip(categorical_features, encoder.categories_)
    ):
        width = len(categories)
        end = offset + width
        contribution_values[:, numeric_end + category_index] = (
            weighted[:, offset:end].sum(axis=1)
        )
        offset = end
    if offset != transformed.shape[1]:
        raise AssertionError("Не все закодированные признаки объяснены.")

    intercept = float(
        classifier.intercept_[0] + np.dot(coefficients, encoded_means)
    )
    logits = classifier.intercept_[0] + transformed @ coefficients
    risks = expit(logits)
    results: List[Dict[str, object]] = []
    for row_index, (_, source_row) in enumerate(rows_df.iterrows()):
        contributions: List[Dict[str, object]] = []
        for feature_index, feature in enumerate(numeric_features):
            feature_value = features.iloc[row_index][feature]
            imputed_value = (
                float(numeric_medians[feature])
                if pd.isna(feature_value)
                else float(feature_value)
            )
            train_mean = float(numeric_means[feature])
            if np.isclose(imputed_value, train_mean, rtol=1e-12, atol=1e-12):
                direction = "average"
            elif imputed_value < train_mean:
                direction = "below"
            else:
                direction = "above"
            contributions.append(
                {
                    "feature": feature,
                    "label": FEATURE_LABELS[feature],
                    "value": _display_value(feature, feature_value),
                    "direction": direction,
                    "training_mean": train_mean,
                    "contribution": float(
                        contribution_values[row_index, feature_index]
                    ),
                }
            )
        for category_index, feature in enumerate(categorical_features):
            category_value = _display_value(feature, source_row[feature])
            contributions.append(
                {
                    "feature": feature,
                    "label": "{} ({})".format(
                        FEATURE_LABELS[feature], category_value
                    ),
                    "value": category_value,
                    "contribution": float(
                        contribution_values[
                            row_index,
                            numeric_end + category_index,
                        ]
                    ),
                }
            )
        contribution_frame = pd.DataFrame(contributions)
        reconstructed = intercept + float(
            contribution_frame["contribution"].sum()
        )
        if not np.isclose(
            reconstructed, logits[row_index], rtol=0.0, atol=1e-10
        ):
            raise AssertionError(
                "Вклады не воспроизводят logit: {:.12f} против {:.12f}."
                .format(reconstructed, logits[row_index])
            )
        positive = (
            contribution_frame.loc[
                contribution_frame["contribution"].gt(0)
            ]
            .sort_values("contribution", ascending=False)
            .head(top)
            .reset_index(drop=True)
        )
        negative = (
            contribution_frame.loc[
                contribution_frame["contribution"].lt(0)
            ]
            .sort_values("contribution", ascending=True)
            .head(top)
            .reset_index(drop=True)
        )
        results.append(
            {
                "intercept": intercept,
                "logit": float(logits[row_index]),
                "risk": float(risks[row_index]),
                "contributions": contribution_frame.sort_values(
                    "contribution", ascending=False
                ).reset_index(drop=True),
                "top_positive": positive,
                "top_negative": negative,
            }
        )
    return results
