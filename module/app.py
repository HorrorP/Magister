"""Русскоязычный прототип панели раннего предупреждения."""

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def _find_root() -> Path:
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for directory in (start, *start.parents):
            if (directory / "data" / "processed").is_dir():
                return directory
    raise FileNotFoundError(
        "Не найден корень проекта с папкой data/processed."
    )


ROOT = _find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.risk_model import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    CUTOFFS,
    explain,
    explain_many,
    load_model,
    score,
    top_n,
)

DEMOGRAPHIC_FEATURES = {
    "age_band",
    "gender",
    "highest_education",
    "imd_band",
    "disability",
}
COURSE_CONTEXT_FEATURES = {
    "code_module",
    "studied_credits",
    "registration_lead_days",
    "module_presentation_length",
}
ASSESSMENT_FEATURES = {
    "assessments_available",
    "assessments_submitted",
    "assessments_missed",
    "submission_rate",
    "mean_submission_delay",
    "late_submission_count",
}
ACTIVITY_FEATURES = {
    "total_clicks",
    "active_days",
    "active_weeks",
    "mean_clicks_per_active_day",
    "median_clicks_per_active_day",
    "weekly_clicks_mean",
    "number_of_inactive_days_before_cutoff",
    "clicks_last_7_days",
    "clicks_last_14_days",
    "active_days_last_14_days",
    "clicks_previous_14_days",
    "weekly_clicks_std",
    "weekly_clicks_trend",
    "activity_change",
}
DUPLICATE_ACTIVITY_FEATURES = {
    "active_days",
    "active_days_last_14_days",
    "number_of_inactive_days_before_cutoff",
}


def _read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    try:
        return pd.read_csv(uploaded_file)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Не удалось прочитать CSV: {}.".format(exc)) from exc


def _validate_input(frame: pd.DataFrame) -> None:
    missing_features = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    missing_keys = sorted(
        set(KEY_COLUMNS + ("cutoff_week",)) - set(frame.columns)
    )
    if missing_features or missing_keys:
        details = []
        if missing_keys:
            details.append("ключевые столбцы: {}".format(", ".join(missing_keys)))
        if missing_features:
            details.append(
                "признаки: {}".format(", ".join(missing_features))
            )
        raise ValueError("В CSV отсутствуют " + "; ".join(details) + ".")
    if frame.empty:
        raise ValueError("В CSV нет строк.")


def _reason_group(feature: str) -> str:
    if feature in DEMOGRAPHIC_FEATURES:
        return "demographic"
    if feature in COURSE_CONTEXT_FEATURES:
        return "course_context"
    if feature in ASSESSMENT_FEATURES:
        return "assessment"
    if feature in ACTIVITY_FEATURES or feature.startswith("clicks_"):
        return "activity"
    return feature


def _numeric_reason(row) -> str:
    feature = row.feature
    direction = row.direction
    if feature == "active_days_last_14_days":
        return (
            "Мало активных дней за последние 14 дней"
            if direction == "below"
            else "Много активных дней за последние 14 дней"
            if direction == "above"
            else "Обычное число активных дней за последние 14 дней"
        )
    if feature == "number_of_inactive_days_before_cutoff":
        return (
            "Давно не было активности: много неактивных дней до среза"
            if direction == "above"
            else "Мало неактивных дней до среза"
            if direction == "below"
            else "Неактивных дней до среза около среднего"
        )
    if feature == "active_days":
        return (
            "Мало активных дней до среза"
            if direction == "below"
            else "Много активных дней до среза"
            if direction == "above"
            else "Число активных дней до среза около среднего"
        )
    if feature.startswith("clicks_"):
        period = {
            "clicks_last_7_days": "за последние 7 дней",
            "clicks_last_14_days": "за последние 14 дней",
            "clicks_previous_14_days": "за предыдущие 14 дней",
        }.get(feature, "до среза")
        direction_text = {
            "below": "ниже среднего",
            "above": "выше среднего",
            "average": "около среднего",
        }[direction]
        return "Клики {} {}".format(period, direction_text)
    direction_text = {
        "below": "ниже среднего",
        "above": "выше среднего",
        "average": "около среднего",
    }[direction]
    return "{} {}".format(row.label, direction_text)


def _reason_text(explanation: Dict[str, object]) -> str:
    positive = explanation["top_positive"]
    if positive.empty:
        return "Положительные вклады относительно среднего не выделены"

    positive_rows = list(positive.itertuples(index=False))
    activity_rows = [
        row for row in positive_rows if _reason_group(row.feature) == "activity"
    ]
    activity_clusters: List[List[object]] = []
    for row in activity_rows:
        mergeable = (
            row.feature in DUPLICATE_ACTIVITY_FEATURES
            or row.feature.startswith("clicks_")
        )
        matching_cluster = next(
            (
                cluster
                for cluster in activity_clusters
                if mergeable
                and all(
                    (
                        member.feature in DUPLICATE_ACTIVITY_FEATURES
                        or member.feature.startswith("clicks_")
                    )
                    and abs(row.contribution - member.contribution) <= 0.01
                    for member in cluster
                )
            ),
            None,
        )
        if matching_cluster is None:
            activity_clusters.append([row])
        else:
            matching_cluster.append(row)

    grouped_reasons: Dict[str, List[Tuple[float, str]]] = {}
    for rows in activity_clusters:
        if len(rows) > 1:
            grouped_reasons.setdefault("activity", []).append(
                (
                    sum(row.contribution for row in rows),
                    "Низкая активность в последние 14 дней",
                )
            )
        else:
            row = rows[0]
            grouped_reasons.setdefault("activity", []).append(
                (row.contribution, _numeric_reason(row))
            )

    non_activity: Dict[str, object] = {}
    for row in positive_rows:
        group = _reason_group(row.feature)
        if group == "activity":
            continue
        if (
            group not in non_activity
            or row.contribution > non_activity[group].contribution
        ):
            non_activity[group] = row
    for group, row in non_activity.items():
        reason = (
            row.label
            if row.feature in CATEGORICAL_FEATURES
            else _numeric_reason(row)
        )
        grouped_reasons[group] = [(row.contribution, reason)]

    distinct = sorted(
        (
            max(candidates, key=lambda candidate: candidate[0])
            for candidates in grouped_reasons.values()
        ),
        key=lambda candidate: candidate[0],
        reverse=True,
    )[:3]
    return "; ".join(reason for _contribution, reason in distinct)


def _risk_table(
    top_rows: pd.DataFrame,
    source: pd.DataFrame,
    model,
    show_fact: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    records: List[Dict[str, object]] = []
    feature_rows = source.set_index(list(KEY_COLUMNS), drop=False)
    source_rows = []
    for row in top_rows.itertuples(index=False):
        key = (row.id_student, row.code_module, row.code_presentation)
        source_row = feature_rows.loc[key]
        if isinstance(source_row, pd.DataFrame):
            if len(source_row) != 1:
                raise ValueError("Для строки списка найдено несколько исходных записей.")
            source_row = source_row.iloc[0]
        source_rows.append(source_row)
    explanations = explain_many(
        model,
        pd.DataFrame(source_rows).reset_index(drop=True),
        top=len(FEATURE_COLUMNS),
    )
    for row, source_row, explanation in zip(
        top_rows.itertuples(index=False), source_rows, explanations
    ):
        reasons = _reason_text(explanation)
        record = {
            "id_student": row.id_student,
            "code_module": row.code_module,
            "code_presentation": row.code_presentation,
            "Индекс риска": 100.0 * float(row.risk),
            "Место в группе": int(row.rank),
            "3 главные причины": reasons,
        }
        if show_fact and "target" in source_row.index:
            record["Факт"] = (
                "Была тишина" if int(source_row["target"]) == 1 else "Были клики"
            )
        records.append(record)
    export = pd.DataFrame(records)
    display_columns = [
        "id_student",
        "code_module",
        "code_presentation",
        "Индекс риска",
        "Место в группе",
        "3 главные причины",
    ]
    if show_fact and "Факт" in export.columns:
        display_columns.append("Факт")
    return export.loc[:, display_columns], export.loc[:, display_columns].copy()


def _show_target_metrics(
    source: pd.DataFrame, scored: pd.DataFrame, selected: pd.DataFrame, n: int
) -> None:
    joined = scored.merge(
        source.loc[:, [*KEY_COLUMNS, "target"]],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    selected_targets = selected.merge(
        source.loc[:, [*KEY_COLUMNS, "target"]],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    positives = int(joined["target"].sum())
    prevalence = float(joined["target"].mean())
    selected_count = len(selected_targets)
    true_positives = int(selected_targets["target"].sum())
    precision = true_positives / selected_count if selected_count else 0.0
    coverage = true_positives / positives if positives else 0.0
    lift = precision / prevalence if prevalence else 0.0
    first, second, third = st.columns(3)
    first.metric("Precision@{} (по списку)".format(n), "{:.1%}".format(precision))
    second.metric("Охват положительных случаев", "{:.1%}".format(coverage))
    third.metric("Лучше случайного списка", "{:.2f}×".format(lift))


def _show_explanation(model, row: pd.DataFrame) -> None:
    explanation = explain(model, row, top=5)
    positive = explanation["top_positive"].copy()
    negative = explanation["top_negative"].copy()
    contributions = pd.concat([negative, positive], ignore_index=True)
    if contributions.empty:
        st.info("У выбранной записи нет ненулевых вкладов признаков.")
        return

    contributions = contributions.sort_values(
        "contribution", ascending=True
    ).reset_index(drop=True)
    colors = [
        "#b23a48" if value < 0 else "#287a55"
        for value in contributions["contribution"]
    ]
    height = max(3.2, 0.42 * len(contributions))
    figure, axis = plt.subplots(figsize=(10, height))
    axis.barh(
        contributions["label"],
        contributions["contribution"],
        color=colors,
    )
    axis.axvline(0, color="#555555", linewidth=0.8)
    axis.set_xlabel("Вклад в логит относительно среднего профиля")
    axis.set_title(
        "Индекс риска {:.1f} | логит {:.3f}".format(
            explanation["risk"] * 100, explanation["logit"]
        )
    )
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
    st.caption(
        "Положительный вклад повышает оценку риска, отрицательный снижает. "
        "Это вклад модели, а не причинное объяснение."
    )


def main() -> None:
    st.set_page_config(
        page_title="Раннее предупреждение OULAD",
        page_icon="📚",
        layout="wide",
    )
    st.cache_resource.clear()
    st.title("Раннее предупреждение: риск тишины")
    st.warning(
        "Модель оценивает риск отсутствия зарегистрированных кликов в следующие "
        "4 недели, а не причину ухода или отчисления. Это сигнал для внимания; "
        "решение принимает преподаватель."
    )

    source_choice = st.sidebar.radio(
        "Источник данных",
        ["Демо: проверочные данные 2014", "Загрузить CSV"],
    )
    uploaded_file = None
    if source_choice == "Демо: проверочные данные 2014":
        data_path = ROOT / "data" / "processed" / "silence_C_dataset.csv"
        if not data_path.is_file():
            st.error("Не найден демо-файл: {}.".format(data_path))
            return
        data = pd.read_csv(data_path)
        data = data.loc[
            data["code_presentation"].astype(str).str.startswith("2014")
        ].copy()
    else:
        uploaded_file = st.sidebar.file_uploader(
            "CSV с признаками silence_C",
            type=["csv"],
            help="Столбец target необязателен. Он нужен только для метрик демо.",
        )
        if uploaded_file is None:
            st.info("Загрузите CSV со схемой silence_C_dataset.csv.")
            return
        try:
            data = _read_uploaded_csv(uploaded_file)
        except ValueError as exc:
            st.error(str(exc))
            return

    try:
        _validate_input(data)
    except ValueError as exc:
        st.error(str(exc))
        return

    data["cutoff_week"] = pd.to_numeric(data["cutoff_week"], errors="coerce")
    if data["cutoff_week"].isna().any():
        st.error("cutoff_week содержит пустые или некорректные значения.")
        return
    week = st.sidebar.selectbox("Неделя среза", CUTOFFS)
    week_data = data.loc[data["cutoff_week"].eq(week)].copy()
    if week_data.empty:
        st.warning("В выбранном CSV нет строк для недели {}.".format(week))
        return

    presentations = sorted(
        {
            (str(module), str(presentation))
            for module, presentation in zip(
                week_data["code_module"], week_data["code_presentation"]
            )
        }
    )
    presentation_options = ["Все курс-запуски"] + [
        "{} / {}".format(module, presentation)
        for module, presentation in presentations
    ]
    selected_presentation = st.sidebar.selectbox(
        "Курс-запуск", presentation_options
    )
    if selected_presentation != "Все курс-запуски":
        selected_module, selected_run = selected_presentation.split(" / ", 1)
        week_data = week_data.loc[
            week_data["code_module"].astype(str).eq(selected_module)
            & week_data["code_presentation"].astype(str).eq(selected_run)
        ].copy()
    n = int(
        st.sidebar.number_input(
            "N студентов на курс-запуск",
            min_value=1,
            max_value=500,
            value=20,
            step=1,
        )
    )
    show_fact = (
        "target" in week_data.columns
        and st.checkbox("Показать факт", value=False)
    )
    model = None
    try:
        model = load_model(int(week))
        scored = score(week_data, int(week))
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return
    if scored.empty:
        st.warning("После проверки схемы не осталось записей для оценки.")
        return

    selected = top_n(scored, n)
    if "target" in week_data.columns:
        _show_target_metrics(week_data, scored, selected, n)
    table, downloadable = _risk_table(
        selected, week_data, model, bool(show_fact)
    )
    st.subheader("Список повышенного риска")
    visible_table = table
    if selected_presentation != "Все курс-запуски":
        visible_table = table.loc[
            :, ["id_student", "3 главные причины", "Индекс риска"]
        ]
    st.dataframe(
        visible_table,
        column_config={
            "id_student": st.column_config.NumberColumn(width=100, format="%d"),
            "code_module": st.column_config.TextColumn(width=100),
            "code_presentation": st.column_config.TextColumn(width=110),
            "Индекс риска": st.column_config.NumberColumn(
                width=110, format="%.2f"
            ),
            "Место в группе": st.column_config.NumberColumn(
                width=80, format="%d"
            ),
            "3 главные причины": st.column_config.TextColumn(width=500),
        },
        height=650,
        hide_index=True,
        width="content",
    )
    st.caption(
        "Индекс используется для ранжирования студентов внутри курса. Это не "
        "вероятность ухода: модель обучена со взвешиванием классов, реальная "
        "доля замолчавших около 4–6%."
    )
    st.download_button(
        "Скачать список CSV",
        data=downloadable.to_csv(index=False).encode("utf-8-sig"),
        file_name="oulad_risk_week{}.csv".format(week),
        mime="text/csv",
    )

    options = list(range(len(selected)))

    def format_student(index: int) -> str:
        row = selected.iloc[index]
        return "{} — {} / {} (индекс риска {:.1f})".format(
            row["id_student"],
            row["code_module"],
            row["code_presentation"],
            row["risk"] * 100,
        )

    student_index = st.selectbox(
        "Выберите студента для объяснения",
        options,
        format_func=format_student,
    )
    chosen = selected.iloc[student_index]
    chosen_mask = (
        week_data["id_student"].eq(chosen["id_student"])
        & week_data["code_module"].eq(chosen["code_module"])
        & week_data["code_presentation"].eq(chosen["code_presentation"])
    )
    chosen_row = week_data.loc[chosen_mask].iloc[[0]]
    st.subheader("Вклады признаков для выбранной записи")
    _show_explanation(model, chosen_row)


if __name__ == "__main__":
    main()
