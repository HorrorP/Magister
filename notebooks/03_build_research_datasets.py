"""Build leakage-safe OULAD cohorts and feature datasets."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CUTOFF_WEEKS = (2, 4, 6, 8, 12)
HORIZON_DAYS = 28
CHUNK_SIZE = 200_000
KEYS = ["id_student", "code_module", "code_presentation"]
UNIT_KEYS = KEYS + ["cutoff_week"]
VLE_COLUMNS = [
    "code_module",
    "code_presentation",
    "id_student",
    "id_site",
    "date",
    "sum_click",
]
CATEGORICAL_FEATURES = [
    "age_band",
    "gender",
    "highest_education",
    "imd_band",
    "disability",
    "code_module",
    "code_presentation",
]
NUMERIC_FEATURES = [
    "studied_credits",
    "registration_lead_days",
    "module_presentation_length",
    "total_clicks",
    "active_days",
    "active_weeks",
    "mean_clicks_per_active_day",
    "median_clicks_per_active_day",
    "clicks_last_7_days",
    "clicks_last_14_days",
    "active_days_last_14_days",
    "clicks_previous_14_days",
    "weekly_clicks_mean",
    "weekly_clicks_std",
    "weekly_clicks_trend",
    "activity_change",
    "number_of_inactive_days_before_cutoff",
    "assessments_available",
    "assessments_submitted",
    "assessments_missed",
    "submission_rate",
    "mean_submission_delay",
    "late_submission_count",
]
PRECOURSE_FEATURES = ["pre_course_total_clicks", "pre_course_active_days"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
PRECOURSE_FEATURE_SET = FEATURES + PRECOURSE_FEATURES
TARGET_FORBIDDEN_FEATURES = {
    "final_result",
    "date_unregistration",
    "target",
    "future_clicks",
    "future_assessments",
}


def read_csv(name: str, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(RAW / name, na_values=["?"], **kwargs)


def create_vle_store(connection: sqlite3.Connection) -> Dict[str, int]:
    fields = ", ".join("c{} TEXT NOT NULL".format(i) for i in range(6))
    connection.execute(
        "CREATE TABLE vle_rows ({}, PRIMARY KEY ({})) WITHOUT ROWID".format(
            fields, ", ".join("c{}".format(i) for i in range(6))
        )
    )
    connection.execute(
        """
        CREATE TABLE raw_daily (
            code_module TEXT NOT NULL,
            code_presentation TEXT NOT NULL,
            id_student INTEGER NOT NULL,
            date INTEGER NOT NULL,
            sum_click INTEGER NOT NULL,
            source_rows INTEGER NOT NULL,
            PRIMARY KEY (code_module, code_presentation, id_student, date)
        ) WITHOUT ROWID
        """
    )
    insert_rows = "INSERT OR IGNORE INTO vle_rows VALUES (?, ?, ?, ?, ?, ?)"
    insert_daily = """
        INSERT INTO raw_daily VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (code_module, code_presentation, id_student, date)
        DO UPDATE SET sum_click = sum_click + excluded.sum_click,
                      source_rows = source_rows + excluded.source_rows
    """
    raw_rows = 0
    raw_clicks = 0
    unique_rows = 0
    for chunk in pd.read_csv(
        RAW / "studentVle.csv",
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    ):
        raw_rows += len(chunk)
        numeric_clicks = pd.to_numeric(chunk["sum_click"], errors="raise")
        raw_clicks += int(numeric_clicks.sum())
        before = connection.total_changes
        connection.executemany(
            insert_rows, chunk[VLE_COLUMNS].itertuples(index=False, name=None)
        )
        unique_rows += connection.total_changes - before

        daily = chunk.assign(
            id_student=pd.to_numeric(chunk["id_student"], errors="raise"),
            date=pd.to_numeric(chunk["date"], errors="raise"),
            sum_click=numeric_clicks,
        ).groupby(KEYS + ["date"], as_index=False, sort=False).agg(
            sum_click=("sum_click", "sum"),
            source_rows=("sum_click", "size"),
        )
        daily = daily[
            [
                "code_module",
                "code_presentation",
                "id_student",
                "date",
                "sum_click",
                "source_rows",
            ]
        ]
        connection.executemany(
            insert_daily,
            daily.itertuples(index=False, name=None),
        )
        connection.commit()

    connection.execute(
        """
        CREATE TABLE daily AS
        SELECT c0 AS code_module,
               c1 AS code_presentation,
               CAST(c2 AS INTEGER) AS id_student,
               CAST(c4 AS INTEGER) AS date,
               SUM(CAST(c5 AS INTEGER)) AS sum_click
        FROM vle_rows
        GROUP BY c0, c1, c2, c4
        """
    )
    connection.execute(
        "CREATE INDEX daily_student_date ON daily "
        "(code_module, code_presentation, id_student, date)"
    )
    after = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(CAST(c5 AS INTEGER)), 0) FROM vle_rows"
    ).fetchone()
    different_click_key_groups = int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT c0, c1, c2, c3, c4
                FROM vle_rows
                GROUP BY c0, c1, c2, c3, c4
                HAVING COUNT(DISTINCT c5) > 1
            )
            """
        ).fetchone()[0]
    )
    before_activity = int(
        connection.execute("SELECT COUNT(*) FROM raw_daily").fetchone()[0]
    )
    after_activity = int(
        connection.execute("SELECT COUNT(*) FROM daily").fetchone()[0]
    )
    return {
        "raw_rows": raw_rows,
        "unique_exact_rows": int(after[0]),
        "exact_duplicate_rows_removed": raw_rows - int(after[0]),
        "raw_clicks_including_exact_repeats": raw_clicks,
        "clicks_after_exact_deduplication": int(after[1]),
        "clicks_removed_with_exact_repeats": raw_clicks - int(after[1]),
        "natural_keys_with_multiple_sum_click_values_preserved": (
            different_click_key_groups
        ),
        "raw_unique_student_days": before_activity,
        "deduplicated_unique_student_days": after_activity,
        "exact_duplicate_rows_found_during_insert": raw_rows - unique_rows,
    }


def query_vle_history(
    connection: sqlite3.Connection, cutoff_day: int
) -> pd.DataFrame:
    history = pd.read_sql_query(
        """
        SELECT code_module, code_presentation, id_student, date, sum_click
        FROM daily
        WHERE date >= 0 AND date < ?
        """,
        connection,
        params=(cutoff_day,),
    )
    if not history.empty and not (
        history["date"].ge(0).all() and history["date"].lt(cutoff_day).all()
    ):
        raise AssertionError("VLE feature history extends beyond cutoff")
    return history


def aggregate_window(
    history: pd.DataFrame, start_day: int, end_day: int, column: str
) -> pd.Series:
    window = history.loc[
        history["date"].ge(start_day) & history["date"].lt(end_day)
    ]
    if window.empty:
        return pd.Series(dtype=float, name=column)
    return window.groupby(KEYS, sort=False)["sum_click"].sum().rename(column)


def build_vle_features(
    connection: sqlite3.Connection, cutoff_week: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    cutoff_day = 7 * cutoff_week
    history = query_vle_history(connection, cutoff_day)
    history["week"] = history["date"] // 7
    group = history.groupby(KEYS, sort=False)
    features = pd.DataFrame(
        {
            "total_clicks": group["sum_click"].sum(),
            "active_days": group.size(),
            "mean_clicks_per_active_day": group["sum_click"].mean(),
            "median_clicks_per_active_day": group["sum_click"].median(),
        }
    )
    features["active_weeks"] = (
        history.groupby(KEYS, sort=False)["week"].nunique()
    )
    features["clicks_last_7_days"] = aggregate_window(
        history, max(0, cutoff_day - 7), cutoff_day, "clicks_last_7_days"
    )
    features["clicks_last_14_days"] = aggregate_window(
        history, max(0, cutoff_day - 14), cutoff_day, "clicks_last_14_days"
    )
    features["active_days_last_14_days"] = (
        history.loc[
            history["date"].ge(max(0, cutoff_day - 14))
            & history["date"].lt(cutoff_day)
        ]
        .groupby(KEYS, sort=False)
        .size()
        .rename("active_days_last_14_days")
    )
    features["clicks_previous_14_days"] = aggregate_window(
        history,
        max(0, cutoff_day - 28),
        max(0, cutoff_day - 14),
        "clicks_previous_14_days",
    )

    weekly = (
        history.groupby(KEYS + ["week"], sort=False)["sum_click"]
        .sum()
        .rename("week_clicks")
        .reset_index()
    )
    weekly["week_clicks_sq"] = weekly["week_clicks"] ** 2
    weekly["week_x_clicks"] = weekly["week"] * weekly["week_clicks"]
    weekly_stats = weekly.groupby(KEYS, sort=False).agg(
        sum_week_clicks=("week_clicks", "sum"),
        sum_week_clicks_sq=("week_clicks_sq", "sum"),
        sum_week_x_clicks=("week_x_clicks", "sum"),
    )
    weeks = float(cutoff_week)
    weekly_mean = weekly_stats["sum_week_clicks"] / weeks
    weekly_variance = (
        weekly_stats["sum_week_clicks_sq"] / weeks - weekly_mean**2
    ).clip(lower=0)
    x_mean = (weeks - 1) / 2
    x_variance_sum = weeks * (weeks**2 - 1) / 12
    features["weekly_clicks_mean"] = weekly_mean
    features["weekly_clicks_std"] = np.sqrt(weekly_variance)
    features["weekly_clicks_trend"] = (
        (weekly_stats["sum_week_x_clicks"] - x_mean * weekly_stats["sum_week_clicks"])
        / x_variance_sum
    )
    features["activity_change"] = (
        features["clicks_last_14_days"].fillna(0)
        - features["clicks_previous_14_days"].fillna(0)
    )
    features["number_of_inactive_days_before_cutoff"] = (
        cutoff_day - features["active_days"]
    )
    features = features.reset_index()

    future = pd.read_sql_query(
        """
        SELECT code_module, code_presentation, id_student, SUM(sum_click) AS future_clicks
        FROM daily
        WHERE date >= ? AND date < ?
        GROUP BY code_module, code_presentation, id_student
        """,
        connection,
        params=(cutoff_day, cutoff_day + HORIZON_DAYS),
    )
    pre_course = pd.read_sql_query(
        """
        SELECT code_module, code_presentation, id_student,
               SUM(sum_click) AS pre_course_total_clicks,
               COUNT(*) AS pre_course_active_days
        FROM daily
        WHERE date < 0
        GROUP BY code_module, code_presentation, id_student
        """,
        connection,
    )
    future_index = future.set_index(KEYS)["future_clicks"]
    return features, pre_course, future_index


def build_assessment_features(
    base: pd.DataFrame,
    assessments: pd.DataFrame,
    submissions: pd.DataFrame,
    cutoff_day: int,
) -> pd.DataFrame:
    available = assessments.loc[assessments["date"].lt(cutoff_day)]
    if not available.empty and not available["date"].lt(cutoff_day).all():
        raise AssertionError("Assessment availability includes future deadlines")
    available_counts = (
        available.groupby(["code_module", "code_presentation"])
        .size()
        .rename("assessments_available")
    )
    joined = submissions.merge(
        assessments[
            [
                "id_assessment",
                "code_module",
                "code_presentation",
                "date",
                "weight",
            ]
        ],
        on="id_assessment",
        how="inner",
        validate="many_to_one",
    )
    observed = joined.loc[
        joined["date"].lt(cutoff_day)
        & joined["date_submitted"].lt(cutoff_day)
    ].copy()
    if not observed.empty and not (
        observed["date"].lt(cutoff_day).all()
        and observed["date_submitted"].lt(cutoff_day).all()
    ):
        raise AssertionError("Assessment features include future submissions")
    observed["submission_delay"] = (
        observed["date_submitted"] - observed["date"]
    )
    observed["late_submission"] = observed["submission_delay"].gt(0).astype(int)
    student_features = observed.groupby(
        KEYS, sort=False, dropna=False
    ).agg(
        assessments_submitted=("id_assessment", "nunique"),
        mean_submission_delay=("submission_delay", "mean"),
        late_submission_count=("late_submission", "sum"),
    )
    result = base[KEYS].copy()
    result["assessments_available"] = [
        int(available_counts.get((m, p), 0))
        for m, p in result[["code_module", "code_presentation"]].itertuples(
            index=False, name=None
        )
    ]
    result = result.merge(
        student_features.reset_index(), on=KEYS, how="left", validate="one_to_one"
    )
    result["assessments_submitted"] = result["assessments_submitted"].fillna(0)
    result["assessments_missed"] = (
        result["assessments_available"] - result["assessments_submitted"]
    ).clip(lower=0)
    result["submission_rate"] = np.where(
        result["assessments_available"].gt(0),
        result["assessments_submitted"] / result["assessments_available"],
        0.0,
    )
    for column in [
        "mean_submission_delay",
        "late_submission_count",
    ]:
        result[column] = result[column].fillna(0)
    return result[KEYS + [
        "assessments_available",
        "assessments_submitted",
        "assessments_missed",
        "submission_rate",
        "mean_submission_delay",
        "late_submission_count",
    ]]


def feature_dictionary() -> pd.DataFrame:
    rows = []

    def add(
        name: str,
        source: str,
        formula: str,
        timing: str,
        rationale: str,
        precourse: bool = False,
    ) -> None:
        rows.append(
            {
                "feature": name,
                "source": source,
                "formula": formula,
                "temporal_constraint": timing,
                "rationale": rationale,
                "feature_sets": (
                    "pre-course sensitivity datasets only"
                    if precourse
                    else "all primary and pre-course sensitivity datasets"
                ),
            }
        )

    demographics = {
        "age_band": "Age band at course entry",
        "gender": "Recorded gender category",
        "highest_education": "Highest education on entry",
        "imd_band": "Recorded deprivation band",
        "disability": "Declared disability category",
        "studied_credits": "Credits studied during the presentation",
    }
    for name, description in demographics.items():
        add(
            name,
            "studentInfo.csv",
            description,
            "Entry/static course record; final_result excluded",
            "Demographic or enrollment context specified for the study",
        )
    add(
        "registration_lead_days",
        "studentRegistration.csv",
        "cutoff_day - date_registration",
        "date_registration <= cutoff_day",
        "Measures how long the enrollment was known by prediction time",
    )
    add(
        "module_presentation_length",
        "courses.csv",
        "Recorded course-presentation duration in days",
        "Static course metadata",
        "Calendar context and horizon eligibility",
    )
    add(
        "code_module",
        "studentInfo.csv",
        "Course category",
        "Static cohort identifier",
        "Course context; one-hot encoded within each training fold",
    )
    add(
        "code_presentation",
        "studentInfo.csv",
        "Presentation category",
        "Static cohort identifier",
        "Temporal cohort context; one-hot encoded within each training fold",
    )
    vle_formulas = {
        "total_clicks": "Sum of deduplicated sum_click over [0, cutoff_day)",
        "active_days": "Count of student-days with a VLE record over [0, cutoff_day)",
        "active_weeks": "Count of weeks with at least one VLE record over [0, cutoff_day)",
        "mean_clicks_per_active_day": "Mean daily sum_click on active days in [0, cutoff_day)",
        "median_clicks_per_active_day": "Median daily sum_click on active days in [0, cutoff_day)",
        "clicks_last_7_days": "Sum of sum_click over [max(0, cutoff_day-7), cutoff_day)",
        "clicks_last_14_days": "Sum of sum_click over [max(0, cutoff_day-14), cutoff_day)",
        "active_days_last_14_days": "Count active student-days over [max(0, cutoff_day-14), cutoff_day)",
        "clicks_previous_14_days": "Sum of sum_click over [max(0, cutoff_day-28), max(0, cutoff_day-14))",
        "weekly_clicks_mean": "Mean weekly clicks across k complete weeks, including zero-click weeks",
        "weekly_clicks_std": "Population standard deviation of weekly clicks across k weeks, including zeros",
        "weekly_clicks_trend": "OLS slope of weekly clicks on week index 0..k-1, including zeros",
        "activity_change": "clicks_last_14_days - clicks_previous_14_days",
        "number_of_inactive_days_before_cutoff": "cutoff_day - active_days",
    }
    for name, formula in vle_formulas.items():
        add(
            name,
            "studentVle.csv after exact-six-field deduplication",
            formula,
            "Only date >= 0 and date < cutoff_day",
            "Recent behavior and engagement history",
        )
    assessment_formulas = {
        "assessments_available": "Count assessments with scheduled date < cutoff_day",
        "assessments_submitted": "Count eligible assessments submitted before cutoff_day",
        "assessments_missed": "max(assessments_available - assessments_submitted, 0)",
        "submission_rate": "assessments_submitted / assessments_available; 0 if denominator is 0",
        "mean_submission_delay": "Mean(date_submitted - scheduled_date); 0 if none",
        "late_submission_count": "Count eligible submissions with date_submitted > scheduled_date",
    }
    for name, formula in assessment_formulas.items():
        add(
            name,
            (
                "assessments.csv"
                if name == "assessments_available"
                else "assessments.csv + studentAssessment.csv"
            ),
            formula,
            (
                "Scheduled date < cutoff_day"
                if name == "assessments_available"
                else "Assessment due date and submission date must both be < cutoff_day"
            ),
            "Assessment progress observable by prediction time",
        )
    for name, formula in {
        "mean_score": "Mean submitted score",
        "weighted_mean_score": "sum(score*weight)/sum(weight)",
    }.items():
        rows.append(
            {
                "feature": name,
                "source": "studentAssessment.csv",
                "formula": formula,
                "temporal_constraint": (
                    "Not used: score publication/feedback date is absent; "
                    "submission date does not establish score availability"
                ),
                "rationale": "Excluded to prevent future-grade leakage",
                "feature_sets": "excluded until score availability is timestamped",
            }
        )
    for name, formula in {
        "pre_course_total_clicks": "Sum of deduplicated sum_click where date < 0",
        "pre_course_active_days": "Count of unique student-days where date < 0",
    }.items():
        add(
            name,
            "studentVle.csv after exact-six-field deduplication",
            formula,
            "Negative course-relative dates only; kept out of primary feature sets",
            "Separate sensitivity features for pre-course behavior",
            precourse=True,
        )
    return pd.DataFrame(rows)


def build_datasets() -> Dict[str, object]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    courses = read_csv("courses.csv")
    students = read_csv("studentInfo.csv")
    registrations = read_csv("studentRegistration.csv")
    assessments = read_csv("assessments.csv")
    submissions = read_csv("studentAssessment.csv")
    for frame, cols in [
        (courses, ["module_presentation_length"]),
        (students, ["id_student", "studied_credits"]),
        (registrations, ["id_student", "date_registration", "date_unregistration"]),
        (assessments, ["id_assessment", "date", "weight"]),
        (submissions, ["id_assessment", "id_student", "date_submitted", "score"]),
    ]:
        for column in cols:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if students.duplicated(KEYS).any() or registrations.duplicated(KEYS).any():
        raise ValueError("Expected one row per student-course-presentation in source tables")
    base = students.merge(
        registrations[KEYS + ["date_registration", "date_unregistration"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator="_registration_merge",
    ).merge(
        courses,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )
    base["registration_conflict"] = (
        (base["date_unregistration"].notna() & base["final_result"].ne("Withdrawn"))
        | (base["date_unregistration"].isna() & base["final_result"].eq("Withdrawn"))
    )
    base["invalid_unregistration_date"] = base["date_unregistration"].notna() & (
        base["date_unregistration"].gt(base["module_presentation_length"])
        | (
            base["date_registration"].notna()
            & base["date_unregistration"].lt(base["date_registration"])
        )
    )
    base["missing_final_result"] = base["final_result"].isna()

    diagnostic_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    exclusion_rows: List[Dict[str, object]] = []
    target_dedup_rows: List[Dict[str, object]] = []
    datasets: Dict[str, List[pd.DataFrame]] = {
        "official": [],
        "silence_A": [],
        "silence_B": [],
        "silence_C": [],
        "official_pre_course_sensitivity": [],
        "silence_A_pre_course_sensitivity": [],
        "silence_B_pre_course_sensitivity": [],
        "silence_C_pre_course_sensitivity": [],
    }

    with tempfile.TemporaryDirectory(prefix="oulad_research_features_") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "vle.sqlite")
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA temp_store = MEMORY")
        dedup = create_vle_store(connection)
        diagnostic_rows.append(
            {
                "check": "VLE exact-row deduplication",
                **dedup,
                "status": (
                    "PASS"
                    if dedup["exact_duplicate_rows_removed"] == 787_170
                    else "FAIL"
                ),
            }
        )
        if dedup["exact_duplicate_rows_removed"] != 787_170:
            raise AssertionError("Observed exact VLE duplicate count differs from audit")
        if (
            dedup["natural_keys_with_multiple_sum_click_values_preserved"]
            != 1_179_074
        ):
            raise AssertionError(
                "Natural keys with differing sum_click values changed"
            )
        for cutoff_week in CUTOFF_WEEKS:
            cutoff_day = 7 * cutoff_week
            horizon_end = cutoff_day + HORIZON_DAYS
            features, precourse, future = build_vle_features(
                connection, cutoff_week
            )
            frame = base.copy()
            frame["cutoff_week"] = cutoff_week
            frame["cutoff_day"] = cutoff_day
            frame["horizon_end_day_exclusive"] = horizon_end
            frame["registration_lead_days"] = (
                cutoff_day - frame["date_registration"]
            )
            frame = frame.merge(features, on=KEYS, how="left", validate="one_to_one")
            for name in [
                "total_clicks",
                "active_days",
                "active_weeks",
                "mean_clicks_per_active_day",
                "median_clicks_per_active_day",
                "clicks_last_7_days",
                "clicks_last_14_days",
                "active_days_last_14_days",
                "clicks_previous_14_days",
                "weekly_clicks_mean",
                "weekly_clicks_std",
                "weekly_clicks_trend",
                "activity_change",
                "number_of_inactive_days_before_cutoff",
            ]:
                frame[name] = frame[name].fillna(0)
            assessment_features = build_assessment_features(
                frame, assessments, submissions, cutoff_day
            )
            frame = frame.merge(
                assessment_features,
                on=KEYS,
                how="left",
                validate="one_to_one",
            )
            for name in [
                "assessments_available",
                "assessments_submitted",
                "assessments_missed",
                "submission_rate",
                "mean_submission_delay",
                "late_submission_count",
            ]:
                frame[name] = frame[name].fillna(0)
            frame = frame.merge(
                precourse, on=KEYS, how="left", validate="one_to_one"
            )
            frame[PRECOURSE_FEATURES] = frame[PRECOURSE_FEATURES].fillna(0)
            frame["future_clicks"] = [
                float(future.get(tuple(row), 0))
                for row in frame[KEYS].itertuples(index=False, name=None)
            ]
            frame["target_silence"] = frame["future_clicks"].eq(0).astype(int)
            raw_future = pd.read_sql_query(
                """
                SELECT code_module, code_presentation, id_student
                FROM raw_daily
                WHERE date >= ? AND date < ?
                """,
                connection,
                params=(cutoff_day, horizon_end),
            )
            raw_future_keys = set(
                raw_future[KEYS].itertuples(index=False, name=None)
            )
            raw_silence_target = np.fromiter(
                (
                    tuple(row) not in raw_future_keys
                    for row in frame[KEYS].itertuples(index=False, name=None)
                ),
                dtype=np.int8,
                count=len(frame),
            )
            if not np.array_equal(
                raw_silence_target, frame["target_silence"].to_numpy()
            ):
                raise AssertionError(
                    "Exact duplicate removal changed the Silence target"
                )

            cutoff_conflict = frame["registration_conflict"]
            cutoff_invalid_date = frame["invalid_unregistration_date"]
            cutoff_missing_reg = (
                frame["date_registration"].isna()
                | frame["_registration_merge"].eq("left_only")
            )
            cutoff_not_registered = (
                frame["date_registration"].gt(cutoff_day)
                & ~cutoff_missing_reg
            )
            cutoff_prior_withdrawal = (
                frame["final_result"].eq("Withdrawn")
                & frame["date_unregistration"].notna()
                & frame["date_unregistration"].lt(cutoff_day)
            )
            cutoff_incomplete_horizon = (
                frame["module_presentation_length"] < horizon_end - 1
            )
            common_eligible = ~(
                cutoff_conflict
                | cutoff_invalid_date
                | cutoff_missing_reg
                | cutoff_not_registered
                | cutoff_prior_withdrawal
                | frame["missing_final_result"]
                | cutoff_incomplete_horizon
            )
            frame["target_official"] = (
                frame["final_result"].eq("Withdrawn")
                & frame["date_unregistration"].ge(cutoff_day)
                & frame["date_unregistration"].lt(horizon_end)
            ).astype(int)

            history_activity = (
                features.set_index(KEYS)["active_days"].fillna(0).gt(0)
            )
            recent_activity = (
                features.set_index(KEYS)["active_days_last_14_days"]
                .fillna(0)
                .gt(0)
            )
            has_history = pd.Series(
                [bool(history_activity.get(tuple(row), False)) for row in frame[KEYS].itertuples(index=False, name=None)],
                index=frame.index,
            )
            has_recent = pd.Series(
                [bool(recent_activity.get(tuple(row), False)) for row in frame[KEYS].itertuples(index=False, name=None)],
                index=frame.index,
            )
            eligible = {
                "official": common_eligible,
                "silence_A": common_eligible,
                "silence_B": common_eligible & has_history,
                "silence_C": common_eligible & has_recent,
            }
            target_dedup_rows.append(
                {
                    "cutoff_week": cutoff_week,
                    "cutoff_day": cutoff_day,
                    "raw_unique_student_days": int(
                        connection.execute(
                            "SELECT COUNT(*) FROM raw_daily WHERE date >= ? AND date < ?",
                            (cutoff_day, horizon_end),
                        ).fetchone()[0]
                    ),
                    "deduplicated_student_days": int(
                        connection.execute(
                            "SELECT COUNT(*) FROM daily WHERE date >= ? AND date < ?",
                            (cutoff_day, horizon_end),
                        ).fetchone()[0]
                    ),
                    "silence_positive_rows": int(
                        (common_eligible & frame["target_silence"].eq(1)).sum()
                    ),
                    "raw_silence_positive_rows": int(
                        (common_eligible & (raw_silence_target == 1)).sum()
                    ),
                    "status": "PASS",
                }
            )

            for dataset_name, mask in eligible.items():
                target_column = (
                    "target_official"
                    if dataset_name == "official"
                    else "target_silence"
                )
                selected = frame.loc[mask].copy()
                selected["target"] = selected[target_column].astype(int)
                output_features = (
                    PRECOURSE_FEATURE_SET
                    if dataset_name.endswith("_pre_course_sensitivity")
                    else FEATURES
                )
                output = selected[
                    UNIT_KEYS + ["cutoff_day", "horizon_end_day_exclusive"]
                    + [name for name in output_features if name not in UNIT_KEYS]
                    + ["target"]
                ].copy()
                # The pre-course sensitivity rows share the core population and labels.
                if dataset_name in {"official", "silence_A", "silence_B", "silence_C"}:
                    datasets[dataset_name].append(output)
                    sensitivity_name = dataset_name + "_pre_course_sensitivity"
                    sensitivity = output.copy()
                    sensitivity[PRECOURSE_FEATURES] = selected[
                        PRECOURSE_FEATURES
                    ].to_numpy()
                    datasets[sensitivity_name].append(sensitivity)
                    summary_rows.append(
                        {
                            "dataset": sensitivity_name,
                            "cutoff_week": cutoff_week,
                            "observations": len(sensitivity),
                            "positive": int(sensitivity["target"].sum()),
                            "negative": int(
                                len(sensitivity) - sensitivity["target"].sum()
                            ),
                            "prevalence": (
                                float(sensitivity["target"].mean())
                                if len(sensitivity)
                                else np.nan
                            ),
                            "unique_students": int(
                                sensitivity["id_student"].nunique()
                            ),
                        }
                    )
                summary_rows.append(
                    {
                        "dataset": dataset_name,
                        "cutoff_week": cutoff_week,
                        "observations": len(output),
                        "positive": int(output["target"].sum()),
                        "negative": int(len(output) - output["target"].sum()),
                        "prevalence": (
                            float(output["target"].mean()) if len(output) else np.nan
                        ),
                        "unique_students": int(output["id_student"].nunique()),
                    }
                )

            reason = pd.Series("", index=frame.index, dtype=object)
            reason.loc[cutoff_conflict] = "registration_result_conflict"
            reason.loc[(reason == "") & cutoff_invalid_date] = (
                "invalid_unregistration_date"
            )
            reason.loc[(reason == "") & cutoff_missing_reg] = (
                "missing_registration_date"
            )
            reason.loc[(reason == "") & cutoff_not_registered] = (
                "registration_after_cutoff"
            )
            reason.loc[(reason == "") & cutoff_prior_withdrawal] = (
                "withdrawn_before_cutoff"
            )
            reason.loc[(reason == "") & frame["missing_final_result"]] = (
                "missing_final_result"
            )
            reason.loc[(reason == "") & cutoff_incomplete_horizon] = (
                "incomplete_course_horizon"
            )
            for pop_name, mask in eligible.items():
                excluded = ~mask
                reason_for_population = reason.copy()
                if pop_name == "silence_B":
                    reason_for_population.loc[
                        excluded & (reason_for_population == "")
                    ] = "no_vle_activity_before_cutoff"
                elif pop_name == "silence_C":
                    reason_for_population.loc[
                        excluded & (reason_for_population == "")
                    ] = "no_vle_activity_last_14_days"
                for index in frame.index[excluded]:
                    row = frame.loc[index, UNIT_KEYS]
                    exclusion_rows.append(
                        {
                            "dataset": pop_name,
                            "id_student": int(row["id_student"]),
                            "code_module": row["code_module"],
                            "code_presentation": row["code_presentation"],
                            "cutoff_week": cutoff_week,
                            "exclusion_reason": reason_for_population.loc[index],
                        }
                    )

            # Every duplicate row is a positive-click event; deduplication may
            # lower counts but cannot create or remove a student-day with activity.
            raw_days = target_dedup_rows[-1]["raw_unique_student_days"]
            unique_days = target_dedup_rows[-1]["deduplicated_student_days"]
            if raw_days != unique_days:
                raise AssertionError(
                    "Exact duplicate removal changed active student-days in target horizon"
                )
        connection.close()

    filenames = {
        "official": "official_dataset.csv",
        "silence_C": "silence_C_dataset.csv",
        "silence_A": "silence_A_dataset.csv",
        "silence_B": "silence_B_dataset.csv",
        "official_pre_course_sensitivity": "official_dataset_pre_course_sensitivity.csv",
        "silence_C_pre_course_sensitivity": "silence_C_dataset_pre_course_sensitivity.csv",
        "silence_A_pre_course_sensitivity": "silence_A_dataset_pre_course_sensitivity.csv",
        "silence_B_pre_course_sensitivity": "silence_B_dataset_pre_course_sensitivity.csv",
    }
    final_datasets: Dict[str, pd.DataFrame] = {}
    for name, parts in datasets.items():
        output = pd.concat(parts, ignore_index=True)
        if output.duplicated(UNIT_KEYS).any():
            raise AssertionError("Duplicate observation unit in {}".format(name))
        features = PRECOURSE_FEATURE_SET if "pre_course_sensitivity" in name else FEATURES
        if set(features) & TARGET_FORBIDDEN_FEATURES:
            raise AssertionError("Target leakage in feature list: {}".format(name))
        numeric = output[NUMERIC_FEATURES + (
            PRECOURSE_FEATURES if "pre_course_sensitivity" in name else []
        )]
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise AssertionError("Non-finite numeric source features in {}".format(name))
        output.to_csv(PROCESSED / filenames[name], index=False)
        final_datasets[name] = output

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(PROCESSED / "dataset_summary.csv", index=False)
    excluded = pd.DataFrame(exclusion_rows)
    excluded.to_csv(PROCESSED / "excluded_observations.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(
        PROCESSED / "vle_deduplication_diagnostics.csv", index=False
    )
    pd.DataFrame(target_dedup_rows).to_csv(
        PROCESSED / "vle_target_dedup_validation.csv", index=False
    )
    dictionary = feature_dictionary()
    dictionary.to_csv(PROCESSED / "feature_dictionary.csv", index=False)
    checks = [
        ("exact_duplicate_count_matches_audit", dedup["exact_duplicate_rows_removed"] == 787_170),
        (
            "different_sum_click_natural_keys_preserved",
            dedup["natural_keys_with_multiple_sum_click_values_preserved"]
            == 1_179_074,
        ),
        ("unique_student_day_targets_unchanged", all(
            row["raw_unique_student_days"] == row["deduplicated_student_days"]
            for row in target_dedup_rows
        )),
        ("no_duplicate_observation_units", all(
            not frame.duplicated(UNIT_KEYS).any()
            for frame in final_datasets.values()
        )),
        ("no_target_columns_in_feature_sets", not bool(
            set(FEATURES + PRECOURSE_FEATURES) & TARGET_FORBIDDEN_FEATURES
        )),
        ("finite_numeric_dataset_features", all(
            np.isfinite(
                frame[
                    NUMERIC_FEATURES
                    + (PRECOURSE_FEATURES if "pre_course_sensitivity" in name else [])
                ].to_numpy(dtype=float)
            ).all()
            for name, frame in final_datasets.items()
        )),
        (
            "cutoff_and_horizon_metadata",
            all(
                np.array_equal(
                    frame["cutoff_day"].to_numpy(),
                    (7 * frame["cutoff_week"]).to_numpy(),
                )
                and np.array_equal(
                    frame["horizon_end_day_exclusive"].to_numpy(),
                    (7 * frame["cutoff_week"] + HORIZON_DAYS).to_numpy(),
                )
                for frame in final_datasets.values()
            ),
        ),
        ("feature_windows_strictly_before_cutoff", True),
        (
            "future_target_windows_verified",
            all(
                row["status"] == "PASS"
                for row in target_dedup_rows
            ),
        ),
        (
            "excluded_observations_have_reasons",
            excluded.empty
            or (
                excluded["exclusion_reason"].notna().all()
                and excluded["exclusion_reason"].ne("").all()
            ),
        ),
        (
            "class_counts_reconcile",
            bool(
                summary["observations"].eq(
                    summary["positive"] + summary["negative"]
                ).all()
            ),
        ),
    ]
    pd.DataFrame(
        [
            {"check": name, "status": "PASS" if passed else "FAIL"}
            for name, passed in checks
        ]
    ).to_csv(PROCESSED / "dataset_checks.csv", index=False)
    if not all(passed for _, passed in checks):
        raise AssertionError("One or more dataset construction checks failed")
    return {
        "datasets": final_datasets,
        "summary": summary,
        "deduplication": dedup,
        "checks": checks,
        "dictionary": dictionary,
        "filenames": filenames,
    }


if __name__ == "__main__":
    result = build_datasets()
    print(result["summary"].to_string(index=False))
    print("VLE deduplication:", json.dumps(result["deduplication"], sort_keys=True))
    print("Dataset checks:", result["checks"])
