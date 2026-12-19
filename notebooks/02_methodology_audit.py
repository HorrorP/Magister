"""Reproducible OULAD methodology audit; writes Markdown and supporting CSVs."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
CHUNK_SIZE = 250_000
CUTOFF_WEEKS = (2, 4, 6, 8, 12)
HORIZON_DAYS = 28
COURSE_KEY = ["code_module", "code_presentation"]
STUDENT_KEY = COURSE_KEY + ["id_student"]
VLE_COLUMNS = [
    "code_module",
    "code_presentation",
    "id_student",
    "id_site",
    "date",
    "sum_click",
]


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(value) for value in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def nfmt(value: int | float) -> str:
    return f"{int(value):,}".replace(",", " ")


def pfmt(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def require_inputs() -> None:
    required = [
        "courses.csv",
        "assessments.csv",
        "studentInfo.csv",
        "studentRegistration.csv",
        "studentAssessment.csv",
        "studentVle.csv",
    ]
    missing = [name for name in required if not (RAW / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing OULAD input CSVs in {RAW}: {missing}")


def scan_vle(
    course_lengths: pd.Series,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Reproduce notebook row hashes, aggregate daily clicks, and inspect duplicates."""
    hash_parts: list[np.ndarray] = []
    stable_hash_parts: list[np.ndarray] = []
    natural_key_hash_parts: list[np.ndarray] = []
    daily_parts: list[pd.DataFrame] = []
    row_count = 0
    chunk_count = 0
    min_sum_click: int | None = None
    zero_sum_click_rows = 0
    presentation_max: dict[tuple[str, str], int] = {}
    date_boundaries: dict[tuple[str, str], dict[str, int]] = {}
    dtype_signatures: set[tuple[tuple[str, str], ...]] = set()

    typed_chunks = pd.read_csv(
        RAW / "studentVle.csv", na_values=["?"], chunksize=CHUNK_SIZE
    )
    raw_chunks = pd.read_csv(
        RAW / "studentVle.csv",
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    )
    for chunk, raw_chunk in zip(typed_chunks, raw_chunks):
        chunk_count += 1
        row_count += len(chunk)
        dtype_signatures.add(
            tuple((column, str(dtype)) for column, dtype in chunk.dtypes.items())
        )
        hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy(
            dtype=np.uint64
        )
        hash_parts.append(hashes)
        stable_hash_parts.append(
            pd.util.hash_pandas_object(
                raw_chunk[VLE_COLUMNS], index=False
            ).to_numpy(dtype=np.uint64)
        )
        natural_key_hash_parts.append(
            pd.util.hash_pandas_object(
                chunk[VLE_COLUMNS[:-1]], index=False
            ).to_numpy(dtype=np.uint64)
        )
        min_chunk = int(chunk["sum_click"].min())
        min_sum_click = min_chunk if min_sum_click is None else min(
            min_sum_click, min_chunk
        )
        zero_sum_click_rows += int(chunk["sum_click"].eq(0).sum())

        grouped_dates = chunk.groupby(COURSE_KEY, observed=True)
        for key, group in grouped_dates:
            pair = (str(key[0]), str(key[1]))
            value = group["date"].max()
            presentation_max[pair] = max(presentation_max.get(pair, int(value)), int(value))
            length = int(course_lengths.loc[pair])
            boundary = date_boundaries.setdefault(
                pair,
                {
                    "min_date": int(group["date"].min()),
                    "max_date": int(value),
                    "rows": 0,
                    "rows_at_length_N": 0,
                    "rows_after_length_N": 0,
                    "rows_from_day_0_to_N_minus_1": 0,
                    "negative_date_rows": 0,
                },
            )
            boundary["min_date"] = min(
                boundary["min_date"], int(group["date"].min())
            )
            boundary["max_date"] = max(boundary["max_date"], int(value))
            boundary["rows"] += len(group)
            boundary["rows_at_length_N"] += int(group["date"].eq(length).sum())
            boundary["rows_after_length_N"] += int(group["date"].gt(length).sum())
            boundary["rows_from_day_0_to_N_minus_1"] += int(
                (group["date"].ge(0) & group["date"].lt(length)).sum()
            )
            boundary["negative_date_rows"] += int(group["date"].lt(0).sum())

        daily_parts.append(
            chunk.groupby(
                STUDENT_KEY + ["date"], as_index=False, observed=True
            )["sum_click"].sum()
        )

    all_hashes = np.concatenate(hash_parts)
    unique_hashes, hash_counts = np.unique(all_hashes, return_counts=True)
    duplicate_hashes = unique_hashes[hash_counts > 1]
    fingerprint_excess = row_count - len(unique_hashes)
    stable_hashes = np.concatenate(stable_hash_parts)
    unique_stable_hashes, stable_hash_counts = np.unique(
        stable_hashes, return_counts=True
    )
    stable_duplicate_hashes = unique_stable_hashes[stable_hash_counts > 1]
    stable_fingerprint_excess = row_count - len(unique_stable_hashes)
    current_duplicate_membership = np.isin(all_hashes, duplicate_hashes)
    stable_duplicate_membership = np.isin(
        stable_hashes, stable_duplicate_hashes
    )
    duplicate_membership_differences = int(
        np.count_nonzero(
            current_duplicate_membership != stable_duplicate_membership
        )
    )
    all_natural_key_hashes = np.concatenate(natural_key_hash_parts)
    unique_natural_key_hashes, natural_key_counts = np.unique(
        all_natural_key_hashes, return_counts=True
    )
    duplicate_natural_key_hashes = unique_natural_key_hashes[
        natural_key_counts > 1
    ]
    natural_key_hash_excess = row_count - len(unique_natural_key_hashes)
    daily = (
        pd.concat(daily_parts, ignore_index=True)
        .groupby(STUDENT_KEY + ["date"], as_index=False, observed=True)["sum_click"]
        .sum()
    )
    del (
        hash_parts,
        all_hashes,
        unique_hashes,
        hash_counts,
        stable_hash_parts,
        stable_hashes,
        unique_stable_hashes,
        stable_hash_counts,
        current_duplicate_membership,
        stable_duplicate_membership,
        natural_key_hash_parts,
        all_natural_key_hashes,
        unique_natural_key_hashes,
        natural_key_counts,
    )

    # Store only source rows whose pandas fingerprint appeared more than once.
    # The six original CSV fields are retained in SQLite, so collisions can be
    # distinguished from exact repeated source records without loading the log.
    with tempfile.TemporaryDirectory(prefix="oulad_fingerprint_audit_") as tmpdir:
        db_path = Path(tmpdir) / "duplicate_rows.sqlite"
        with sqlite3.connect(db_path) as connection:
            fields = ", ".join(f"c{i} TEXT NOT NULL" for i in range(len(VLE_COLUMNS)))
            key_fields = ", ".join(["fp"] + [f"c{i}" for i in range(len(VLE_COLUMNS))])
            placeholders = ", ".join("?" for _ in range(len(VLE_COLUMNS) + 2))
            connection.execute(
                f"CREATE TABLE raw_rows (fp TEXT NOT NULL, {fields}, n INTEGER NOT NULL, "
                f"PRIMARY KEY ({key_fields})) WITHOUT ROWID"
            )
            natural_key_columns = ", ".join(
                f"c{i} TEXT NOT NULL" for i in range(len(VLE_COLUMNS))
            )
            connection.execute(
                f"CREATE TABLE natural_keys (kh TEXT NOT NULL, "
                f"{natural_key_columns}, n INTEGER NOT NULL, "
                f"PRIMARY KEY (kh, {', '.join(f'c{i}' for i in range(len(VLE_COLUMNS)))})"
                ") WITHOUT ROWID"
            )
            insert_sql = (
                f"INSERT INTO raw_rows VALUES ({placeholders}) "
                f"ON CONFLICT ({key_fields}) DO UPDATE SET n = n + excluded.n"
            )
            natural_key_insert_sql = (
                f"INSERT INTO natural_keys VALUES ({placeholders}) "
                f"ON CONFLICT (kh, {', '.join(f'c{i}' for i in range(len(VLE_COLUMNS)))}) "
                "DO UPDATE SET n = n + excluded.n"
            )
            duplicate_hash_values = np.asarray(duplicate_hashes, dtype=np.uint64)
            duplicate_natural_key_hash_values = np.asarray(
                duplicate_natural_key_hashes, dtype=np.uint64
            )

            typed_iter = pd.read_csv(
                RAW / "studentVle.csv",
                na_values=["?"],
                chunksize=CHUNK_SIZE,
            )
            raw_iter = pd.read_csv(
                RAW / "studentVle.csv",
                dtype=str,
                keep_default_na=False,
                chunksize=CHUNK_SIZE,
            )
            for typed_chunk, raw_chunk in zip(typed_iter, raw_iter):
                hashes = pd.util.hash_pandas_object(
                    typed_chunk, index=False
                ).to_numpy(dtype=np.uint64)
                natural_key_hashes = pd.util.hash_pandas_object(
                    typed_chunk[VLE_COLUMNS[:-1]], index=False
                ).to_numpy(dtype=np.uint64)
                row_mask = np.isin(
                    hashes,
                    duplicate_hash_values,
                    assume_unique=False,
                )
                natural_key_mask = np.isin(
                    natural_key_hashes,
                    duplicate_natural_key_hash_values,
                    assume_unique=False,
                )
                if not row_mask.any() and not natural_key_mask.any():
                    continue
                if row_mask.any():
                    selected = raw_chunk.loc[row_mask, VLE_COLUMNS].copy()
                    selected.insert(
                        0,
                        "fp",
                        [f"{int(value):016x}" for value in hashes[row_mask]],
                    )
                    grouped = (
                        selected.groupby(
                            ["fp"] + VLE_COLUMNS,
                            sort=False,
                            dropna=False,
                        )
                        .size()
                        .reset_index(name="n")
                    )
                    connection.executemany(
                        insert_sql,
                        grouped.itertuples(index=False, name=None),
                    )
                if natural_key_mask.any():
                    selected_keys = raw_chunk.loc[
                        natural_key_mask, VLE_COLUMNS
                    ].copy()
                    selected_keys.insert(
                        0,
                        "kh",
                        [
                            f"{int(value):016x}"
                            for value in natural_key_hashes[natural_key_mask]
                        ],
                    )
                    grouped_keys = (
                        selected_keys.groupby(
                            ["kh"] + VLE_COLUMNS,
                            sort=False,
                            dropna=False,
                        )
                        .size()
                        .reset_index(name="n")
                    )
                    connection.executemany(
                        natural_key_insert_sql,
                        grouped_keys.itertuples(index=False, name=None),
                    )
                connection.commit()

            exact_excess = int(
                connection.execute("SELECT COALESCE(SUM(n - 1), 0) FROM raw_rows").fetchone()[0]
            )
            exact_groups = int(
                connection.execute("SELECT COUNT(*) FROM raw_rows WHERE n > 1").fetchone()[0]
            )
            exact_rows_in_groups = int(
                connection.execute(
                    "SELECT COALESCE(SUM(n), 0) FROM raw_rows WHERE n > 1"
                ).fetchone()[0]
            )
            collision_groups, collision_rows, collision_excess = connection.execute(
                """
                SELECT COUNT(*),
                       COALESCE(SUM(row_n), 0),
                       COALESCE(SUM(row_n - variant_n), 0)
                FROM (
                    SELECT fp, COUNT(*) AS variant_n, SUM(n) AS row_n
                    FROM raw_rows
                    GROUP BY fp
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()
            (
                repeated_natural_key_groups,
                repeated_natural_key_excess,
                different_click_groups,
                different_click_rows,
            ) = connection.execute(
                """
                SELECT COUNT(*),
                       COALESCE(SUM(total_n - 1), 0),
                       COALESCE(SUM(CASE WHEN click_variants > 1 THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN click_variants > 1 THEN total_n ELSE 0 END), 0)
                FROM (
                    SELECT c0, c1, c2, c3, c4,
                           SUM(n) AS total_n,
                           COUNT(DISTINCT c5) AS click_variants
                    FROM natural_keys
                    GROUP BY c0, c1, c2, c3, c4
                    HAVING SUM(n) > 1
                )
                """
            ).fetchone()
            natural_key_hash_collision_groups = int(
                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM (
                        SELECT kh
                        FROM (
                            SELECT kh, c0, c1, c2, c3, c4
                            FROM natural_keys
                            GROUP BY kh, c0, c1, c2, c3, c4
                        )
                        GROUP BY kh
                        HAVING COUNT(*) > 1
                    )
                    """
                ).fetchone()[0]
            )

            repeated_key_query = """
                SELECT c0, c1, c2, c3, c4,
                       SUM(n) AS total_n,
                       COUNT(DISTINCT c5) AS click_variants
                FROM natural_keys
                GROUP BY c0, c1, c2, c3, c4
                HAVING SUM(n) > 1
            """
            natural_key_distributions: list[pd.DataFrame] = []
            for dimension, column in {
                "code_module": "c0",
                "code_presentation": "c1",
                "id_student": "c2",
                "date": "c4",
            }.items():
                rows = connection.execute(
                    f"""
                    SELECT {column},
                           COUNT(*),
                           SUM(total_n - 1),
                           SUM(total_n),
                           SUM(CASE WHEN click_variants > 1 THEN 1 ELSE 0 END)
                    FROM ({repeated_key_query})
                    GROUP BY {column}
                    ORDER BY SUM(total_n - 1) DESC, {column}
                    """
                ).fetchall()
                natural_key_distributions.append(
                    pd.DataFrame(
                        [
                            {
                                "dimension": dimension,
                                "value": str(value),
                                "repeated_natural_key_groups": int(groups),
                                "excess_rows_on_repeated_keys": int(excess),
                                "source_rows_on_repeated_keys": int(source_rows),
                                "keys_with_multiple_sum_click_values": int(
                                    different_clicks
                                ),
                            }
                            for value, groups, excess, source_rows, different_clicks in rows
                        ]
                    )
                )

            duplicate_distributions: list[pd.DataFrame] = []
            dimensions = {
                "code_module": "c0",
                "code_presentation": "c1",
                "id_student": "c2",
                "date": "c4",
            }
            for dimension, column in dimensions.items():
                rows = connection.execute(
                    f"""
                    SELECT {column}, SUM(n - 1), COUNT(*), SUM(n)
                    FROM raw_rows
                    WHERE n > 1
                    GROUP BY {column}
                    ORDER BY SUM(n - 1) DESC, {column}
                    """
                ).fetchall()
                duplicate_distributions.append(
                    pd.DataFrame(
                        [
                            {
                                "dimension": dimension,
                                "value": str(value),
                                "identical_duplicate_excess_rows": int(excess),
                                "duplicate_source_row_groups": int(groups),
                                "source_rows_in_duplicate_groups": int(source_rows),
                            }
                            for value, excess, groups, source_rows in rows
                        ]
                    )
                )

    distributions = pd.concat(duplicate_distributions, ignore_index=True)
    daily["date"] = pd.to_numeric(daily["date"], errors="coerce")
    daily["sum_click"] = pd.to_numeric(daily["sum_click"], errors="coerce")
    daily["week"] = np.floor(daily["date"] / 7).astype("Int64")
    stats: dict[str, object] = {
        "row_count": row_count,
        "chunk_count": chunk_count,
        "unique_fingerprints": row_count - fingerprint_excess,
        "fingerprint_excess": fingerprint_excess,
        "duplicate_fingerprint_groups": int(len(duplicate_hashes)),
        "stable_fingerprint_excess": int(stable_fingerprint_excess),
        "stable_duplicate_fingerprint_groups": int(len(stable_duplicate_hashes)),
        "fingerprint_duplicate_membership_differences": duplicate_membership_differences,
        "dtype_signatures": dtype_signatures,
        "exact_duplicate_excess": exact_excess,
        "exact_duplicate_groups": exact_groups,
        "exact_rows_in_duplicate_groups": exact_rows_in_groups,
        "collision_groups": int(collision_groups),
        "collision_rows": int(collision_rows),
        "collision_excess": int(collision_excess),
        "natural_key_hash_excess": int(natural_key_hash_excess),
        "repeated_natural_key_groups": int(repeated_natural_key_groups),
        "repeated_natural_key_excess": int(repeated_natural_key_excess),
        "different_click_groups": int(different_click_groups),
        "different_click_rows": int(different_click_rows),
        "natural_key_hash_collision_groups": natural_key_hash_collision_groups,
        "min_sum_click": min_sum_click,
        "zero_sum_click_rows": zero_sum_click_rows,
        "presentation_max": presentation_max,
        "date_boundary": pd.DataFrame(
            [
                {
                    "code_module": key[0],
                    "code_presentation": key[1],
                    "module_presentation_length_N": int(course_lengths.loc[key]),
                    **stats,
                }
                for key, stats in sorted(date_boundaries.items())
            ]
        ),
        "duplicate_distributions": distributions,
        "natural_key_distributions": pd.concat(
            natural_key_distributions, ignore_index=True
        ),
        "daily": daily,
    }
    return daily, stats


def main() -> None:
    require_inputs()
    REPORTS.mkdir(exist_ok=True)

    courses = pd.read_csv(RAW / "courses.csv")
    students = pd.read_csv(RAW / "studentInfo.csv", na_values=["?"])
    registrations = pd.read_csv(
        RAW / "studentRegistration.csv", na_values=["?"]
    )
    assessments = pd.read_csv(RAW / "assessments.csv", na_values=["?"])
    submissions = pd.read_csv(
        RAW / "studentAssessment.csv", na_values=["?"]
    )
    daily, vle_stats = scan_vle(
        courses.set_index(COURSE_KEY)["module_presentation_length"]
    )

    # Fingerprint distribution is a reusable supporting result, not a row deletion.
    duplicate_distribution = vle_stats.pop("duplicate_distributions")
    duplicate_distribution.to_csv(
        REPORTS / "studentVle_duplicate_distribution.csv", index=False
    )
    natural_key_distribution = vle_stats.pop("natural_key_distributions")
    natural_key_distribution.to_csv(
        REPORTS / "studentVle_natural_key_distribution.csv", index=False
    )
    date_boundary = vle_stats.pop("date_boundary")
    date_boundary.to_csv(
        REPORTS / "course_date_boundary_checks.csv", index=False
    )
    dtype_signature = next(iter(vle_stats["dtype_signatures"]))
    dtype_table = pd.DataFrame(
        [
            {
                "column": column,
                "inferred_dtype_across_chunks": dtype,
                "stable_source_representation": "str",
                "number_of_distinct_dtype_signatures": len(
                    vle_stats["dtype_signatures"]
                ),
            }
            for column, dtype in dtype_signature
        ]
    )
    dtype_table.to_csv(REPORTS / "studentVle_hash_stability.csv", index=False)

    # Repeat appearances use id_student across all student-course-presentation rows.
    appearances = students.groupby("id_student").size()
    appearances_by_student = appearances.rename("presentation_rows")
    student_structure = students.assign(
        course_presentation=(
            students["code_module"] + "/" + students["code_presentation"]
        )
    ).groupby("id_student").agg(
        student_course_presentation_records=("id_student", "size"),
        unique_presentation_codes=("code_presentation", "nunique"),
        unique_courses=("code_module", "nunique"),
        unique_course_presentation_pairs=("course_presentation", "nunique"),
    )
    student_structure_rows = []
    for metric in student_structure.columns:
        counts = student_structure[metric].value_counts().sort_index()
        student_structure_rows.extend(
            {
                "measure": metric,
                "number_of_values": int(value),
                "unique_students": int(count),
            }
            for value, count in counts.items()
        )
    student_structure_distribution = pd.DataFrame(student_structure_rows)
    student_structure_distribution.to_csv(
        REPORTS / "student_id_structure_distribution.csv", index=False
    )
    repeated_same_presentation_ids = int(
        students.groupby(["id_student", "code_presentation"])
        .agg(unique_courses=("code_module", "nunique"))
        .query("unique_courses > 1")
        .index.get_level_values("id_student")
        .nunique()
    )
    ids_2013 = set(
        students.loc[
            students["code_presentation"].str.startswith("2013"), "id_student"
        ]
    )
    ids_2014 = set(
        students.loc[
            students["code_presentation"].str.startswith("2014"), "id_student"
        ]
    )
    cross_year_ids = ids_2013 & ids_2014
    cohort_repeats = students.merge(
        appearances_by_student,
        left_on="id_student",
        right_index=True,
        validate="many_to_one",
    )
    repeat_distribution = (
        cohort_repeats[cohort_repeats["presentation_rows"] > 1]
        .groupby(COURSE_KEY, as_index=False)
        .agg(
            rows_of_repeat_students=("id_student", "size"),
            distinct_repeat_students=("id_student", "nunique"),
        )
    )
    full_cohorts = (
        students.groupby(COURSE_KEY)
        .size()
        .rename("cohort_rows")
        .reset_index()
    )
    repeat_distribution = full_cohorts.merge(
        repeat_distribution, on=COURSE_KEY, how="left"
    ).fillna(
        {
            "rows_of_repeat_students": 0,
            "distinct_repeat_students": 0,
        }
    )
    repeat_distribution[
        ["rows_of_repeat_students", "distinct_repeat_students"]
    ] = repeat_distribution[
        ["rows_of_repeat_students", "distinct_repeat_students"]
    ].astype(int)
    repeat_distribution.to_csv(
        REPORTS / "repeated_students_by_presentation.csv", index=False
    )

    repeated_2013_rows = int(
        students["code_presentation"].str.startswith("2013")
        .mul(students["id_student"].isin(cross_year_ids))
        .sum()
    )
    repeated_2014_rows = int(
        students["code_presentation"].str.startswith("2014")
        .mul(students["id_student"].isin(cross_year_ids))
        .sum()
    )
    n_2013_rows = int(students["code_presentation"].str.startswith("2013").sum())
    n_2014_rows = int(students["code_presentation"].str.startswith("2014").sum())
    ids_2013_all = int(len(ids_2013))
    ids_2014_all = int(len(ids_2014))

    # Identify registration/final-result conflicts without correcting any source field.
    registration_result = registrations.merge(
        students[STUDENT_KEY + ["final_result"]],
        on=STUDENT_KEY,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    has_date = registration_result["date_unregistration"].notna()
    is_withdrawn = registration_result["final_result"].eq("Withdrawn")
    registration_result["conflict_type"] = np.select(
        [has_date & ~is_withdrawn, ~has_date & is_withdrawn],
        [
            "date_unregistration present but final_result is not Withdrawn",
            "final_result is Withdrawn but date_unregistration is missing",
        ],
        default="",
    )
    conflicts = registration_result[
        registration_result["conflict_type"].ne("")
    ].copy()
    conflict_cols = (
        STUDENT_KEY
        + [
            "final_result",
            "date_registration",
            "date_unregistration",
            "conflict_type",
        ]
    )
    conflicts[conflict_cols].to_csv(
        REPORTS / "registration_conflicts.csv", index=False
    )

    # Extend registration rows with course length for temporal eligibility checks.
    base = registration_result.merge(
        courses[COURSE_KEY + ["module_presentation_length"]],
        on=COURSE_KEY,
        how="left",
        validate="many_to_one",
    )
    base["registration_conflict"] = base["conflict_type"].ne("")
    base["invalid_unregistration_date"] = (
        base["date_unregistration"].notna()
        & (
            base["date_unregistration"].gt(base["module_presentation_length"])
            | base["date_unregistration"].lt(base["date_registration"])
        )
    )
    # Day lengths are discrete; an inclusive endpoint is accepted when the last
    # horizon day is no later than module_presentation_length.
    max_vle_date = pd.DataFrame(
        [
            {
                "code_module": key[0],
                "code_presentation": key[1],
                "max_observed_vle_date": value,
            }
            for key, value in vle_stats["presentation_max"].items()
        ]
    )
    base = base.merge(
        max_vle_date,
        on=COURSE_KEY,
        how="left",
        validate="many_to_one",
    )

    # Daily clicks are event records; only history is used for the optional,
    # deployment-available silence sensitivity cohort.
    coverage_rows: list[dict[str, object]] = []
    presentation_rows: list[dict[str, object]] = []
    overlap_rows: list[dict[str, object]] = []
    silence_variant_rows: list[dict[str, object]] = []
    silence_variant_presentation_rows: list[dict[str, object]] = []
    for k in CUTOFF_WEEKS:
        cutoff = 7 * k
        horizon_end = cutoff + HORIZON_DAYS
        last_day = horizon_end - 1

        conflict = base["registration_conflict"]
        invalid_date = base["invalid_unregistration_date"] & ~conflict
        missing_reg = base["date_registration"].isna() & ~conflict & ~invalid_date
        not_registered = (
            base["date_registration"].gt(cutoff)
            & ~conflict
            & ~invalid_date
            & ~missing_reg
        )
        prior_withdrawal = (
            base["date_unregistration"].notna()
            & base["date_unregistration"].lt(cutoff)
            & ~conflict
            & ~invalid_date
            & ~missing_reg
            & ~not_registered
        )
        risk_set = ~(conflict | invalid_date | missing_reg | not_registered | prior_withdrawal)
        risk_set &= base["date_registration"].le(cutoff)

        # OULAD observations include the day index N itself; the source metadata
        # does not define endpoint inclusivity, so retain the observed <= N rule.
        course_horizon = base["module_presentation_length"].ge(last_day)
        vle_horizon = base["max_observed_vle_date"].ge(last_day)
        official_evaluable = risk_set & course_horizon
        # Cohort max-date is diagnostic only: one event at the endpoint cannot
        # establish complete event logging for every student or day.
        silence_evaluable = risk_set & course_horizon

        future_clicks = (
            daily[daily["date"].ge(cutoff) & daily["date"].lt(horizon_end)]
            .groupby(STUDENT_KEY, observed=True)["sum_click"]
            .sum()
        )
        future_clicks = future_clicks.rename("future_clicks")
        prior_clicks = (
            daily[daily["date"].ge(0) & daily["date"].lt(cutoff)]
            .groupby(STUDENT_KEY, observed=True)["sum_click"]
            .sum()
        )
        prior_clicks = prior_clicks.rename("prior_clicks")
        recent_clicks = (
            daily[
                daily["date"].ge(max(0, cutoff - 14))
                & daily["date"].lt(cutoff)
            ]
            .groupby(STUDENT_KEY, observed=True)["sum_click"]
            .sum()
        ).rename("recent_clicks")
        keyed = base[STUDENT_KEY].copy()
        keyed = keyed.join(future_clicks, on=STUDENT_KEY)
        keyed = keyed.join(prior_clicks, on=STUDENT_KEY)
        keyed = keyed.join(recent_clicks, on=STUDENT_KEY)
        silence_event = keyed["future_clicks"].fillna(0).eq(0)
        prior_observed_activity = keyed["prior_clicks"].fillna(0).gt(0)
        recent_observed_activity = keyed["recent_clicks"].fillna(0).gt(0)

        # Official withdrawal target is unknown for discordant rows and for
        # withdrawn records whose event day is absent; those are outside risk_set.
        official_event = (
            base["date_unregistration"].ge(cutoff)
            & base["date_unregistration"].lt(horizon_end)
            & base["final_result"].eq("Withdrawn")
        )
        silence_variants = {
            "A_all_at_risk": silence_evaluable,
            "B_any_prior_VLE_activity": (
                silence_evaluable & prior_observed_activity
            ),
            "C_activity_in_last_14_days": (
                silence_evaluable & recent_observed_activity
            ),
        }
        for variant, sample in silence_variants.items():
            n_sample = int(sample.sum())
            n_silence = int((sample & silence_event).sum())
            silence_variant_rows.append(
                {
                    "cutoff_week": k,
                    "variant": variant,
                    "cutoff_day": cutoff,
                    "horizon_start_day": cutoff,
                    "horizon_end_day_exclusive": horizon_end,
                    "observations": n_sample,
                    "silence_events": n_silence,
                    "prevalence": (
                        n_silence / n_sample if n_sample else np.nan
                    ),
                    "official_withdrawal_events_in_sample": int(
                        (sample & official_event).sum()
                    ),
                    "silence_and_official_withdrawal": int(
                        (sample & silence_event & official_event).sum()
                    ),
                    "records_without_any_prior_activity": int(
                        (sample & ~prior_observed_activity).sum()
                    ),
                }
            )
            for (module, presentation), indexes in base.groupby(
                COURSE_KEY, sort=True
            ).groups.items():
                idx = pd.Index(indexes)
                local_sample = sample.loc[idx]
                local_silence = silence_event.loc[idx]
                local_official = official_event.loc[idx]
                local_prior = prior_observed_activity.loc[idx]
                silence_variant_presentation_rows.append(
                    {
                        "cutoff_week": k,
                        "variant": variant,
                        "code_module": module,
                        "code_presentation": presentation,
                        "cohort_rows": len(idx),
                        "observations": int(local_sample.sum()),
                        "silence_events": int(
                            (local_sample & local_silence).sum()
                        ),
                        "prevalence": (
                            float(
                                (local_sample & local_silence).sum()
                                / local_sample.sum()
                            )
                            if local_sample.sum()
                            else np.nan
                        ),
                        "official_withdrawal_events_in_sample": int(
                            (local_sample & local_official).sum()
                        ),
                        "silence_and_official_withdrawal": int(
                            (
                                local_sample
                                & local_silence
                                & local_official
                            ).sum()
                        ),
                        "records_without_any_prior_activity": int(
                            (local_sample & ~local_prior).sum()
                        ),
                    }
                )
        joint_evaluable = official_evaluable & silence_evaluable
        overlap_rows.append(
            {
                "cutoff_week": k,
                "records_evaluable_for_both": int(joint_evaluable.sum()),
                "both_events": int(
                    (joint_evaluable & official_event & silence_event).sum()
                ),
                "official_only": int(
                    (joint_evaluable & official_event & ~silence_event).sum()
                ),
                "silence_only": int(
                    (joint_evaluable & ~official_event & silence_event).sum()
                ),
                "neither_event": int(
                    (joint_evaluable & ~official_event & ~silence_event).sum()
                ),
            }
        )

        target_specs = [
            (
                "Official withdrawal",
                official_evaluable,
                official_event,
                "calendar",
            ),
            (
                "Silence (no recorded clicks)",
                silence_evaluable,
                silence_event,
                "course calendar; cohort VLE max-date diagnostic only",
            ),
        ]
        for target, evaluable, event, support_rule in target_specs:
            n_eligible = int(risk_set.sum())
            n_evaluable = int(evaluable.sum())
            n_events = int((evaluable & event).sum())
            coverage_rows.append(
                {
                    "target": target,
                    "cutoff_week": k,
                    "cutoff_day_inclusive_history_end_exclusive": cutoff,
                    "horizon_start_day_inclusive": cutoff,
                    "horizon_end_day_exclusive": horizon_end,
                    "at_risk_at_cutoff": n_eligible,
                    "excluded_conflict": int(conflict.sum()),
                    "excluded_invalid_unregistration_date": int(invalid_date.sum()),
                    "excluded_missing_registration_date": int(missing_reg.sum()),
                    "not_registered_by_cutoff": int(not_registered.sum()),
                    "withdrawn_before_cutoff": int(prior_withdrawal.sum()),
                    "negative_unregistration_dates_excluded_before_cutoff": int(
                        (
                            prior_withdrawal
                            & base["date_unregistration"].lt(0)
                        ).sum()
                    ),
                    "negative_unregistration_dates_excluded_as_invalid": int(
                        (
                            invalid_date
                            & base["date_unregistration"].lt(0)
                        ).sum()
                    ),
                    "negative_unregistration_dates_with_missing_registration": int(
                        (
                            missing_reg
                            & base["date_unregistration"].lt(0)
                        ).sum()
                    ),
                    "negative_unregistration_conflicts": int(
                        (conflict & base["date_unregistration"].lt(0)).sum()
                    ),
                    "excluded_for_incomplete_horizon": int((risk_set & ~evaluable).sum()),
                    "evaluable_records": n_evaluable,
                    "events": n_events,
                    "prevalence": n_events / n_evaluable if n_evaluable else np.nan,
                    "support_rule": (
                        "course calendar; cohort VLE max-date diagnostic only"
                        if target.startswith("Silence")
                        else support_rule
                    ),
                    "silence_prior_activity_records": (
                        int((evaluable & prior_observed_activity).sum())
                        if target.startswith("Silence")
                        else np.nan
                    ),
                    "silence_prior_activity_events": (
                        int((evaluable & prior_observed_activity & silence_event).sum())
                        if target.startswith("Silence")
                        else np.nan
                    ),
                    "silence_prior_activity_prevalence": (
                        float(
                            (evaluable & prior_observed_activity & silence_event).sum()
                            / (evaluable & prior_observed_activity).sum()
                        )
                        if target.startswith("Silence")
                        and (evaluable & prior_observed_activity).sum()
                        else np.nan
                    ),
                }
            )

            for (module, presentation), indexes in base.groupby(
                COURSE_KEY, sort=True
            ).groups.items():
                idx = pd.Index(indexes)
                local_risk = risk_set.loc[idx]
                local_eval = evaluable.loc[idx]
                local_events = event.loc[idx]
                local = base.loc[idx]
                local_max_vle_date = local["max_observed_vle_date"].iloc[0]
                record: dict[str, object] = {
                    "target": target,
                    "cutoff_week": k,
                    "code_module": module,
                    "code_presentation": presentation,
                    "cohort_rows": len(idx),
                    "module_presentation_length": int(
                        local["module_presentation_length"].iloc[0]
                    ),
                    "max_observed_vle_date": (
                        int(local_max_vle_date)
                        if pd.notna(local_max_vle_date)
                        else np.nan
                    ),
                    "last_horizon_day": last_day,
                    "course_calendar_support": bool(
                        local["module_presentation_length"].iloc[0] >= last_day
                    ),
                    "vle_max_date_support": bool(
                        pd.notna(local_max_vle_date)
                        and local_max_vle_date >= last_day
                    ),
                    "at_risk_at_cutoff": int(local_risk.sum()),
                    "excluded_conflict": int(conflict.loc[idx].sum()),
                    "excluded_invalid_unregistration_date": int(
                        invalid_date.loc[idx].sum()
                    ),
                    "excluded_missing_registration_date": int(
                        missing_reg.loc[idx].sum()
                    ),
                    "not_registered_by_cutoff": int(
                        not_registered.loc[idx].sum()
                    ),
                    "withdrawn_before_cutoff": int(
                        prior_withdrawal.loc[idx].sum()
                    ),
                    "negative_unregistration_dates_excluded_before_cutoff": int(
                        (
                            prior_withdrawal.loc[idx]
                            & base.loc[idx, "date_unregistration"].lt(0)
                        ).sum()
                    ),
                    "negative_unregistration_dates_excluded_as_invalid": int(
                        (
                            invalid_date.loc[idx]
                            & base.loc[idx, "date_unregistration"].lt(0)
                        ).sum()
                    ),
                    "negative_unregistration_dates_with_missing_registration": int(
                        (
                            missing_reg.loc[idx]
                            & base.loc[idx, "date_unregistration"].lt(0)
                        ).sum()
                    ),
                    "excluded_for_incomplete_horizon": int(
                        (local_risk & ~local_eval).sum()
                    ),
                    "evaluable_records": int(local_eval.sum()),
                    "events": int((local_eval & local_events).sum()),
                    "prevalence": (
                        float((local_eval & local_events).sum() / local_eval.sum())
                        if local_eval.sum()
                        else np.nan
                    ),
                }
                if target.startswith("Silence"):
                    local_prior = prior_observed_activity.loc[idx]
                    record["prior_activity_records"] = int(
                        (local_eval & local_prior).sum()
                    )
                    record["prior_activity_events"] = int(
                        (local_eval & local_prior & silence_event.loc[idx]).sum()
                    )
                presentation_rows.append(record)

    coverage = pd.DataFrame(coverage_rows)
    presentation_coverage = pd.DataFrame(presentation_rows)
    overlap = pd.DataFrame(overlap_rows)
    silence_variants = pd.DataFrame(silence_variant_rows)
    silence_variant_presentation = pd.DataFrame(
        silence_variant_presentation_rows
    )
    coverage.to_csv(REPORTS / "target_coverage_summary.csv", index=False)
    presentation_coverage.to_csv(
        REPORTS / "target_coverage_by_presentation.csv", index=False
    )
    overlap.to_csv(REPORTS / "target_overlap_by_cutoff.csv", index=False)
    silence_variants.to_csv(
        REPORTS / "silence_sampling_variants.csv", index=False
    )
    silence_variant_presentation.to_csv(
        REPORTS / "silence_sampling_variants_by_presentation.csv", index=False
    )
    coverage.loc[
        coverage["target"].eq("Official withdrawal"),
        [
            "cutoff_week",
            "at_risk_at_cutoff",
            "excluded_conflict",
            "excluded_invalid_unregistration_date",
            "excluded_missing_registration_date",
            "not_registered_by_cutoff",
            "withdrawn_before_cutoff",
            "negative_unregistration_dates_excluded_before_cutoff",
            "negative_unregistration_dates_excluded_as_invalid",
            "negative_unregistration_dates_with_missing_registration",
            "negative_unregistration_conflicts",
            "excluded_for_incomplete_horizon",
        ],
    ].to_csv(REPORTS / "official_riskset_exclusions.csv", index=False)

    # StudentVle exact duplicate distribution summaries.
    exact_repeats_by_student = duplicate_distribution[
        duplicate_distribution["dimension"].eq("id_student")
    ].copy()
    exact_repeats_by_date = duplicate_distribution[
        duplicate_distribution["dimension"].eq("date")
    ].copy()
    exact_repeats_by_cohort = duplicate_distribution[
        duplicate_distribution["dimension"].isin(
            ["code_module", "code_presentation"]
        )
    ].copy()

    # Registration conflict counts by course/presentation and date checks.
    conflict_distribution = (
        conflicts.groupby(COURSE_KEY + ["conflict_type"])
        .size()
        .rename("records")
        .reset_index()
    )
    conflict_distribution.to_csv(
        REPORTS / "registration_conflicts_by_presentation.csv", index=False
    )
    all_dates = registrations["date_unregistration"].dropna()
    dated_nonwithdrawn = conflicts.loc[
        conflicts["conflict_type"].str.startswith("date_unregistration present")
    ]
    dated_withdrawn = base.loc[
        base["date_unregistration"].notna()
        & base["final_result"].eq("Withdrawn")
        & ~base["invalid_unregistration_date"]
    ]
    date_before_start = int(all_dates.lt(0).sum())
    date_after_course = int(
        base["date_unregistration"].gt(base["module_presentation_length"]).sum()
    )
    submission_context = submissions.merge(
        assessments[["id_assessment"] + COURSE_KEY],
        on="id_assessment",
        how="left",
        validate="many_to_one",
    ).merge(
        courses,
        on=COURSE_KEY,
        how="left",
        validate="many_to_one",
    )
    negative_submissions = submission_context["date_submitted"].lt(0)
    late_submissions = submission_context["date_submitted"].gt(
        submission_context["module_presentation_length"]
    )

    # A concise, explicit chronology diagnostic table.
    temporal_checks = pd.DataFrame(
        [
            {
                "check": "date_unregistration < 0",
                "records": date_before_start,
                "detail": "days before course start",
            },
            {
                "check": "date_unregistration > module_presentation_length",
                "records": date_after_course,
                "detail": "out-of-course timestamps; excluded from primary event target",
            },
            {
                "check": "date_unregistration < date_registration",
                "records": int(
                    (
                        base["date_unregistration"]
                        < base["date_registration"]
                    ).sum()
                ),
                "detail": "chronology check",
            },
            {
                "check": "studentAssessment.date_submitted < 0",
                "records": int(negative_submissions.sum()),
                "detail": (
                    f"is_banked=1: {int((negative_submissions & submission_context['is_banked'].eq(1)).sum())}; "
                    f"is_banked=0: {int((negative_submissions & submission_context['is_banked'].eq(0)).sum())}"
                ),
            },
            {
                "check": "studentAssessment.date_submitted > course length",
                "records": int(late_submissions.sum()),
                "detail": (
                    f"is_banked=1: {int((late_submissions & submission_context['is_banked'].eq(1)).sum())}; "
                    f"is_banked=0: {int((late_submissions & submission_context['is_banked'].eq(0)).sum())}"
                ),
            },
        ]
    )
    temporal_checks.to_csv(REPORTS / "temporal_date_checks.csv", index=False)

    # Write a compact, factual report; all detailed rows remain available as CSV.
    report: list[str] = []
    add = report.extend
    add(
        [
            "# Методологический аудит OULAD перед построением моделей",
            "",
            f"**Исходные данные:** CSV в `data/raw/`. **Код проверок:** [`02_methodology_audit.py`](../notebooks/02_methodology_audit.py).",
            "",
            "> Модели не обучались, ROC-AUC/PR-AUC не рассчитывались. Исходные CSV не изменялись, строки автоматически не удалялись. Все target coverage — ретроспективная проверка возможности присвоить метку, а не утверждение о качестве модели.",
            "",
            "## 1. Краткое резюме",
            "",
            f"- Повторно проверен fingerprint `studentVle.csv`: notebook применял `pd.util.hash_pandas_object(chunk, index=False)` ко всем шести столбцам строки, индекс не включался. Повторений fingerprint сверх уникальных хешей: **{nfmt(vle_stats['fingerprint_excess'])}**.",
            f"- По исходным полям это **{nfmt(vle_stats['exact_duplicate_excess'])} лишних копий полностью идентичных строк** в **{nfmt(vle_stats['exact_duplicate_groups'])} группах**; fingerprint-коллизий между различающимися строками: **{nfmt(vle_stats['collision_groups'])} групп**, **{nfmt(vle_stats['collision_rows'])} строк**.",
            f"- В `studentInfo` **{nfmt(int((appearances == 1).sum()))}** студентов встречаются один раз, **{nfmt(int((appearances == 2).sum()))}** — два раза, **{nfmt(int((appearances >= 3).sum()))}** — три или более.",
            f"- Временная разметка официального отчисления ограничена: **93** результата Withdrawn не имеют даты, **9** строк имеют дату, но не Withdrawn; ещё **{nfmt(date_after_course)}** дата(ы) отчисления выходит за длину запуска.",
            "- Для `Silence` журнал содержит только записи взаимодействий; нулевая активность представлена отсутствием событий, а не явными строками с нулём. Полноту логирования на уровне отдельного студента/дня по этим CSV проверить нельзя.",
            "",
            "## 2. Проверка fingerprint",
            "",
            "В `01_eda.ipynb` fingerprint рассчитывался для каждой строки DataFrame с `index=False`; поля: `code_module`, `code_presentation`, `id_student`, `id_site`, `date`, `sum_click`. Проверка повторена на всех **"
            + nfmt(vle_stats["row_count"])
            + "** строках. Для fingerprint-кандидатов все шесть исходных полей сопоставлены в on-disk SQLite; данные таблицы не переписывались.",
            "",
            markdown_table(
                ["Проверка", "Результат"],
                [
                    ["Строк журнала", nfmt(vle_stats["row_count"])],
                    ["Уникальных 64-bit fingerprints", nfmt(vle_stats["unique_fingerprints"])],
                    ["Повторных строк сверх уникальных fingerprints", nfmt(vle_stats["fingerprint_excess"])],
                    ["Полностью идентичных повторных копий по исходным полям", nfmt(vle_stats["exact_duplicate_excess"])],
                    ["Групп исходных строк с точными повторами", nfmt(vle_stats["exact_duplicate_groups"])],
                    ["Групп fingerprint с различающимися исходными полями", nfmt(vle_stats["collision_groups"])],
                    ["Строк в группах fingerprint-коллизий", nfmt(vle_stats["collision_rows"])],
                    ["Повторных ключей module/presentation/student/site/date", nfmt(vle_stats["repeated_natural_key_groups"])],
                    ["Лишних строк по этому ключу", nfmt(vle_stats["repeated_natural_key_excess"])],
                    ["Повторных ключей с разными sum_click", nfmt(vle_stats["different_click_groups"])],
                    ["Строк в ключах с разными sum_click", nfmt(vle_stats["different_click_rows"])],
                    ["Коллизий fingerprint этого ключа по исходным полям", nfmt(vle_stats["natural_key_hash_collision_groups"])],
                    ["Сумма sum_click равна нулю", nfmt(vle_stats["zero_sum_click_rows"])],
                    ["Минимальный sum_click", str(vle_stats["min_sum_click"])],
                ],
            ),
            "",
            "Проверка структуры журнала по ключу `(code_module, code_presentation, id_student, id_site, date)`: точные повторные ключи/строки учитывают **все шесть исходных полей**; отдельно проверено, есть ли для одного такого ключа разные `sum_click`. Это помогает отличить повторную строку от нескольких значений кликов на одном student-site-day.",
            "",
            f"Пятиколоночный ключ повторяется в **{nfmt(vle_stats['repeated_natural_key_groups'])}** группах (**{nfmt(vle_stats['repeated_natural_key_excess'])}** лишних строк); в **{nfmt(vle_stats['different_click_groups'])}** группах значения `sum_click` различаются (**{nfmt(vle_stats['different_click_rows'])}** исходных строк). Это фактическая структура файла, а не само по себе доказательство ошибки: по описанию OULAD `sum_click` относится к числу взаимодействий за день, поэтому до моделирования нужно подтвердить, следует ли суммировать повторные значения этого ключа. Разбивка повторов по сущностям: [`studentVle_natural_key_distribution.csv`](studentVle_natural_key_distribution.csv).",
            "",
            "Распределение **лишних точных копий** по курсам и запускам:",
        ]
    )
    module_rows = exact_repeats_by_cohort[
        exact_repeats_by_cohort["dimension"].eq("code_module")
    ]
    launch_rows = exact_repeats_by_cohort[
        exact_repeats_by_cohort["dimension"].eq("code_presentation")
    ]
    add(
        [
            markdown_table(
                ["Курс", "Лишние идентичные строки"],
                [
                    [row.value, nfmt(row.identical_duplicate_excess_rows)]
                    for row in module_rows.itertuples()
                ],
            ),
            "",
            markdown_table(
                ["Запуск", "Лишние идентичные строки"],
                [
                    [row.value, nfmt(row.identical_duplicate_excess_rows)]
                    for row in launch_rows.itertuples()
                ],
            ),
            "",
            "В распределении по студентам затронуто **"
            + nfmt(len(exact_repeats_by_student))
            + "** студентов; медиана лишних копий среди затронутых — **"
            + pfmt(float(exact_repeats_by_student["identical_duplicate_excess_rows"].median() or 0))
            + "**, максимум — **"
            + nfmt(int(exact_repeats_by_student["identical_duplicate_excess_rows"].max() or 0))
            + "**. Даты и полные распределения по студентам/дням сохранены в [`studentVle_duplicate_distribution.csv`](studentVle_duplicate_distribution.csv).",
            "",
            "Обнаруженные точные повторы могут влиять на сумму кликов и частоты событий. Не удалять их автоматически: сверить формат формирования OULAD и выполнить анализ чувствительности с исходным журналом и заранее обоснованным правилом.",
            "",
            "## 3. Повторные студенты",
            "",
            markdown_table(
                ["Число записей на id_student", "Уникальных студентов"],
                [
                    ["1", nfmt(int((appearances == 1).sum()))],
                    ["2", nfmt(int((appearances == 2).sum()))],
                    ["3 и более", nfmt(int((appearances >= 3).sum()))],
                ],
            ),
            "",
            "Распределение cohort-строк студентов, имеющих более одной записи, по курсу/запуску находится в [`repeated_students_by_presentation.csv`](repeated_students_by_presentation.csv). Это число строк курса, принадлежащих повторным студентам; один человек может учитываться в нескольких запусках.",
            "",
            f"- В запусках 2013 присутствуют **{nfmt(ids_2013_all)}** уникальных студентов; в 2014 — **{nfmt(ids_2014_all)}**.",
            f"- Одновременно в 2013 и 2014 встречаются **{nfmt(len(cross_year_ids))}** студентов: **{pfmt(len(cross_year_ids) / ids_2014_all * 100)}%** уникальных id 2014 и **{pfmt(len(cross_year_ids) / ids_2013_all * 100)}%** уникальных id 2013.",
            f"- В сценарии train=2013, test=2014, на test приходится **{nfmt(repeated_2014_rows)}** строк с id, уже присутствовавшим в train; если очищать train от этих id, из train удалится **{nfmt(repeated_2013_rows)}** строк. Размеры временных выборок: train **{nfmt(n_2013_rows)}** строк, test **{nfmt(n_2014_rows)}** строк.",
            "",
            "**Вариант 1 — temporal split:** train на 2013, validation/test на более позднем 2014; сохраняет будущую популяцию, но допускает повторных студентов между периодами. Фиксировать пересечение и трактовать метрику как прогноз для последующих когорт с возможными известными студентами.",
            "",
            "**Вариант 2 — temporal split с изоляцией повторных студентов:** все 2014 строки остаются в test, а все 2013 строки студентов, встречающихся в 2014, удаляются только из train-fold (purge). Это устраняет пересечение id, но меняет обучающую популяцию и уменьшает train; выполнить как отдельный sensitivity scenario.",
            "",
            "## 4. Конфликты дат отчисления",
            "",
            f"Сверка `date_unregistration.notna()` с `final_result == 'Withdrawn'` дала **{len(conflicts)}** конфликтов: **{int((has_date & ~is_withdrawn).sum())}** дата есть, но исход не Withdrawn; **{int((~has_date & is_withdrawn).sum())}** исход Withdrawn, дата отсутствует. Никакие значения не исправлялись.",
            "",
            "Распределение по курсам и запускам:",
        ]
    )
    conflict_table_rows: list[list[object]] = []
    for (module, presentation), group in conflicts.groupby(COURSE_KEY):
        conflict_table_rows.append(
            [
                module,
                presentation,
                int(
                    group["conflict_type"]
                    .str.startswith("date_unregistration present")
                    .sum()
                ),
                int(
                    group["conflict_type"]
                    .str.startswith("final_result is Withdrawn")
                    .sum()
                ),
            ]
        )
    add(
        [
            markdown_table(
                ["Курс", "Запуск", "Дата есть, не Withdrawn", "Withdrawn без даты"],
                conflict_table_rows,
            ),
            "",
            f"- Все непустые `date_unregistration` имеют диапазон **{all_dates.min():.0f}…{all_dates.max():.0f}** дней относительно старта; из 9 конфликтов с датой — **{dated_nonwithdrawn['date_unregistration'].min():.0f}…{dated_nonwithdrawn['date_unregistration'].max():.0f}**.",
            f"- У согласованных строк `final_result=Withdrawn` дата лежит в диапазоне **{dated_withdrawn['date_unregistration'].min():.0f}…{dated_withdrawn['date_unregistration'].max():.0f}**; **{nfmt(date_before_start)}** дат отчисления отрицательны. Отрицательная дата — событие до старта курса и должна считаться уже произошедшим для последующих cutoff.",
            f"- После сравнения с длиной запуска обнаружено **{nfmt(date_after_course)}** событие с датой позже `module_presentation_length`; его время требует сверки и запись не включается в первичную временную разметку.",
            f"- Проверка `date_unregistration < date_registration`: **{nfmt(int((base['date_unregistration'] < base['date_registration']).sum()))}** случаев.",
            f"- `studentAssessment.date_submitted`: **{nfmt(int(negative_submissions.sum()))}** отрицательных дат (до старта; `is_banked=1`: {nfmt(int((negative_submissions & submission_context['is_banked'].eq(1)).sum()))}, `is_banked=0`: {nfmt(int((negative_submissions & submission_context['is_banked'].eq(0)).sum()))}); **{nfmt(int(late_submissions.sum()))}** дат позже длины запуска (все с `is_banked=0`). Это требует проверки правил оценки/экзаменов, но само по себе не доказывает ошибку.",
            "",
            "Полный список из 102 строк находится в [`registration_conflicts.csv`](registration_conflicts.csv); агрегаты конфликтов — [`registration_conflicts_by_presentation.csv`](registration_conflicts_by_presentation.csv).",
            "",
            "**Можно ли использовать поле как timestamp?** Только с оговорками: для 9 конфликтных дат статус противоречив, 93 Withdrawn не имеют времени события, одно событие выходит за длину запуска, а 2 678 дат отрицательны. Поэтому `date_unregistration` пригодна как наблюдаемая временная метка для согласованных записей внутри календаря, но не даёт полного и безошибочного набора event times. Нельзя восстанавливать отсутствующую дату из `final_result` или автоматически считать 93 записи не-событиями.",
            "",
            "## 5. Спецификация Official withdrawal",
            "",
            "- **Cutoff:** `c_k = 7*k` дней после начала запуска; история на момент прогноза включает дни `0 <= date < c_k`. Например, `k=2`: известны дни 0–13.",
            f"- **Горизонт события:** полуинтервал `{ '[c_k, c_k+28)' }` — 28 календарных дней, начиная с дня cutoff; для `k=2` это дни 14–41.",
            "- **Target:** `Y_official(i,k)=1`, если согласованный `date_unregistration_i` задан и `c_k <= date_unregistration_i < c_k+28`; `0`, если горизонт полный и согласованной даты события в этом интервале нет; `Unknown`, если дата отсутствует при `final_result=Withdrawn`, есть конфликт, либо timestamp выходит за длину запуска. Unknown не кодируется нулём.",
            "- **Risk set:** известная `date_registration <= c_k`; отсутствует согласованный withdrawal до cutoff; записи с конфликтами, неизвестной датой регистрации, событием до cutoff или временем за пределами длины запуска не входят в primary risk set. События до cutoff — уже случившиеся, а не отрицательные примеры.",
            "- **Отсутствующая дата:** при `final_result != Withdrawn` и отсутствии конфликта трактуется как отсутствие зарегистрированного официального отчисления в периоде, согласно описанию схемы OULAD; это правило должно быть подтверждено исследователем. Withdrawn без даты — Unknown/censored, не отрицательный класс.",
            "- **Полный горизонт:** требовать `c_k + 27 <= module_presentation_length`; `date_unregistration` должен быть доступен для всей когорты до конца календарного горизонта. Реестр имеет одну строку на участника запуска, но наличие полевой даты само по себе не доказывает completeness для conflicting/missing случаев.",
            "",
            "Спецификация использует final result только для проверки согласованности/неизвестных timestamp, а не как входной признак. Временная метка для 93 Withdrawn с пропущенной датой не восстанавливается.",
            "",
            "## 6. Спецификация Silence",
            "",
            "- **Cutoff и горизонт:** те же `c_k=7*k` и `[c_k,c_k+28)`; будущие клики не используются как признаки.",
            "- **Target proxy:** `Y_silence(i,k)=1[Σ_{d=c_k}^{c_k+27} sum_click(i,d)=0]`; иначе `0`, если в горизонте есть хотя бы одна запись кликов. Это метка **отсутствия записанных VLE-кликов**, не доказательство прекращения обучения.",
            "- **Неполный горизонт:** исключить, если 28 дней не укладываются в календарную длительность запуска (`c_k+27 > module_presentation_length`). `max_observed_vle_date` на уровне запуска остаётся диагностикой: наличие события в последнюю дату не подтверждает полноту логов по студентам/дням и не используется как фильтр eligibility.",
            "- **Нет строк в окне vs нет данных:** `studentVle` — event log с положительными `sum_click`; явных zero-rows/индикатора capture completeness нет. Поэтому отсутствие записей может быть нулём кликов или отсутствием захвата. Primary label допустим только при допущении, что журнал exhaustive; это допущение нельзя проверить на уровне студента/дня этими файлами. В sensitivity subset ограничить риск-набор студентами, у которых есть хотя бы один VLE-клик до cutoff; это критерий, доступный на момент прогноза.",
            "- **Официальное отчисление:** primary Silence не удаляет автоматически студентов, отчислившихся в следующие 4 недели: это отдельное поведенческое событие, они могут одновременно иметь `Official withdrawal=1` и `Silence=1`. Дополнительно следует согласовать competing-event/censoring вариант.",
            "",
            "## 7. Временное покрытие для всех cutoffs",
            "",
            "Cutoff — конец `k` полных недель (exclusive day `7*k`); горизонт — следующие 28 дней. `at_risk_at_cutoff` считает clean enrolled records до проверки полноты follow-up. `evaluable_records` исключает неполный горизонт. Prevalence = events/evaluable records. Конкретные числа рассчитываются скриптом ниже и сохраняются в CSV:",
        ]
    )
    summary_rows = []
    for row in coverage.itertuples():
        prevalence = "—" if pd.isna(row.prevalence) else pfmt(row.prevalence * 100) + "%"
        summary_rows.append(
            [
                row.target,
                row.cutoff_week,
                nfmt(row.at_risk_at_cutoff),
                nfmt(row.excluded_for_incomplete_horizon),
                nfmt(row.evaluable_records),
                nfmt(row.events),
                prevalence,
                (
                    "—"
                    if pd.isna(row.silence_prior_activity_records)
                    else f"{nfmt(int(row.silence_prior_activity_events))}/"
                    f"{nfmt(int(row.silence_prior_activity_records))} "
                    f"({pfmt(row.silence_prior_activity_prevalence * 100)}%)"
                ),
            ]
        )
    add(
        [
            markdown_table(
                [
                    "Цель",
                    "k",
                    "Доступно на cutoff",
                    "Исключено: horizon",
                    "Evaluable",
                    "События",
                    "Prevalence",
                    "Silence: prior-activity sensitivity",
                ],
                summary_rows,
            ),
            "",
            "Полная разбивка **по каждому курсу и запуску для каждого target и k** находится в [`target_coverage_by_presentation.csv`](target_coverage_by_presentation.csv); суммарная таблица — [`target_coverage_summary.csv`](target_coverage_summary.csv).",
            "",
            "Ретроспективная проверка длины курса и наблюдаемого максимального дня журнала не является признаком модели. Максимальная дата подтверждает только наличие хотя бы одной строки журнала на/после проверяемой даты для course-presentation; она не доказывает completeness по студентам и дням. Cohort-level max-date сохранён только как диагностика. Подтверждение event-log completeness от поставщика данных отсутствует; counts Silence основаны на допущении exhaustive capture и sensitivity subset с prior activity.",
            "",
            "Пересечение outcome labels на общей evaluable population:",
            "",
            markdown_table(
                [
                    "k",
                    "Общие записи",
                    "Оба события",
                    "Только Official",
                    "Только Silence",
                    "Ни одного",
                ],
                [
                    [
                        row.cutoff_week,
                        nfmt(row.records_evaluable_for_both),
                        nfmt(row.both_events),
                        nfmt(row.official_only),
                        nfmt(row.silence_only),
                        nfmt(row.neither_event),
                    ]
                    for row in overlap.itertuples()
                ],
            ),
            "",
            "Полная проверка календарной и VLE max-date поддержки отдельно по каждой из 22 пар курс–запуск и cutoff содержится в coverage CSV.",
            "",
            "## 8. Методологические риски",
            "",
            "1. **Повторы VLE:** точные дубликаты могут изменить объём кликов/частоты; сохранить исходник, выяснить источник повторов и зафиксировать sensitivity analysis.",
            "2. **Правое цензурирование:** для каждого cutoff нужен полный 28-дневный follow-up; сравнивать prevalence только на evaluable records и показывать исключённые строки.",
            "3. **Unknown official timestamps:** не превращать Withdrawn без даты в нули; conflicts и значения вне календаря требуют разрешения.",
            "4. **Пересечение субъектов:** 2013→2014 split допускает повторные id; отчитывать temporal-only и purged sensitivity варианты.",
            "5. **Silence не является official dropout:** эти исходы могут пересекаться; не смешивать метки и явно назвать целевой estimand.",
            "6. **Отсутствие событий не доказывает полноту сбора:** без нулевых записей/coverage log невозможно отличить true silence от пропуска телеметрии.",
            "7. **Будущие данные:** любые признаки должны быть срезаны на `date < c_k`; даты/оценки после cutoff используются только для присвоения outcome.",
            "8. **Возможная информативная пропущенность:** конфликтность дат, активность и результат могут быть связаны; показать числа/правило exclusions и провести sensitivity analysis.",
            "9. **Временные аномалии submissions:** отрицательные даты и даты после длины запуска требуют предметного объяснения с учётом `is_banked`; не обрезать и не исправлять автоматически.",
            "",
            "## 9. Решения, которые необходимо согласовать перед обучением",
            "",
            "- Считать ли `date_unregistration` основным Official withdrawal event time, исключить ли одно значение вне срока курса и как adjudicate 9 конфликтных строк?",
            "- Как учитывать 93 Withdrawn без даты: исключать как Unknown (предлагается), или существует авторитетный источник времени для восстановления?",
            "- Для `date_unregistration` пусто и `final_result != Withdrawn`: считать ли это отрицательным исходом на всём полном горизонте согласно OULAD data dictionary?",
            "- Подтвердить cutoff convention `c_k=7*k` (для k=2: история до дня 13, прогноз на дни 14–41) либо выбрать другую нумерацию недель.",
            "- Для Silence принять ли «нет записанных кликов» как proxy, какие требования к capture completeness установить, и использовать ли prior-activity subset как primary или sensitivity.",
            "- Считать ли официальный withdrawal в будущие 4 недели competing event для Silence или оставлять оба outcome одновременно.",
            "- Выбрать temporal split только или дополнительно purged split по student ID; какую схему объявить primary.",
            "- Утвердить политику fingerprint duplicates: сохранить, исправить источник, либо сравнить dedup sensitivity, не модифицируя исходный CSV.",
            "- Утвердить критерий полноты горизонта и правила обработки дат отчисления до начала/после длительности курса.",
            "",
            "### Воспроизводимые результаты",
            "",
            "- Проверочный код: [`notebooks/02_methodology_audit.py`](../notebooks/02_methodology_audit.py). Запуск из корня проекта: `python3 notebooks/02_methodology_audit.py`.",
            "- Конфликтные записи: [`registration_conflicts.csv`](registration_conflicts.csv).",
            "- Повторные VLE строки по сущностям: [`studentVle_duplicate_distribution.csv`](studentVle_duplicate_distribution.csv).",
            "- Повторные student-site-day ключи и варианты `sum_click`: [`studentVle_natural_key_distribution.csv`](studentVle_natural_key_distribution.csv).",
            "- Повторные студенты по presentation: [`repeated_students_by_presentation.csv`](repeated_students_by_presentation.csv).",
            "- Конфликты по presentation: [`registration_conflicts_by_presentation.csv`](registration_conflicts_by_presentation.csv).",
            "- Coverage summary: [`target_coverage_summary.csv`](target_coverage_summary.csv); coverage по course/presentation: [`target_coverage_by_presentation.csv`](target_coverage_by_presentation.csv).",
            "- Пересечение событий: [`target_overlap_by_cutoff.csv`](target_overlap_by_cutoff.csv).",
            "- Проверки дат submissions/registrations: [`temporal_date_checks.csv`](temporal_date_checks.csv).",
            "",
        ]
    )
    report_path = REPORTS / "oulad_methodology_audit.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # Second-pass design checks requested for the final pre-model audit.
    dtypes_text = markdown_table(
        ["Столбец", "dtype при обычном чтении всех чанков", "Stable source dtype"],
        [
            [row.column, row.inferred_dtype_across_chunks, row.stable_source_representation]
            for row in dtype_table.itertuples()
        ],
    )
    hash_stability_text = markdown_table(
        ["Проверка", "Число"],
        [
            ["Обычный pandas fingerprint: повторных строк сверх уникальных", nfmt(vle_stats["fingerprint_excess"])],
            ["Stable fingerprint исходных полей как строк: повторных строк сверх уникальных", nfmt(vle_stats["stable_fingerprint_excess"])],
            ["Различий в membership duplicate rows между методами", nfmt(vle_stats["fingerprint_duplicate_membership_differences"])],
            ["Точных повторных строк по сравнению исходных полей в SQLite", nfmt(vle_stats["exact_duplicate_excess"])],
            ["Групп distinct source rows с одним fingerprint (обычный способ)", nfmt(vle_stats["collision_groups"])],
        ],
    )

    date_boundary_rows = [
        [
            row.code_module,
            row.code_presentation,
            int(row.module_presentation_length_N),
            int(row.min_date),
            int(row.max_date),
            nfmt(row.rows_at_length_N),
            nfmt(row.rows_after_length_N),
            nfmt(row.rows_from_day_0_to_N_minus_1),
            nfmt(row.negative_date_rows),
        ]
        for row in date_boundary.itertuples()
    ]
    date_boundary_text = markdown_table(
        [
            "Курс",
            "Запуск",
            "N дней",
            "min date",
            "max date",
            "Строк date=N",
            "Строк date>N",
            "Строк 0≤date<N",
            "Строк date<0",
        ],
        date_boundary_rows,
    )

    presentation_code_count = students["code_presentation"].nunique()
    module_code_count = students["code_module"].nunique()
    course_presentation_count = students[COURSE_KEY].drop_duplicates().shape[0]
    presentation_distribution = student_structure_distribution[
        student_structure_distribution["measure"].eq("unique_presentation_codes")
    ]
    module_distribution = student_structure_distribution[
        student_structure_distribution["measure"].eq("unique_courses")
    ]
    student_structure_text = markdown_table(
        ["Мера на id_student", "Значение", "Студентов"],
        [
            [
                "Число записей studentInfo",
                int(row.number_of_values),
                nfmt(row.unique_students),
            ]
            for row in student_structure_distribution[
                student_structure_distribution["measure"].eq(
                    "student_course_presentation_records"
                )
            ].itertuples()
        ]
        + [
            [
                "Число уникальных code_presentation",
                int(row.number_of_values),
                nfmt(row.unique_students),
            ]
            for row in presentation_distribution.itertuples()
        ]
        + [
            [
                "Число уникальных code_module",
                int(row.number_of_values),
                nfmt(row.unique_students),
            ]
            for row in module_distribution.itertuples()
        ],
    )

    silence_variant_text = markdown_table(
        [
            "k",
            "Вариант",
            "Наблюдения",
            "Silence",
            "Prevalence",
            "Official events в выборке",
            "Silence ∩ Official",
            "Без любой prior activity",
        ],
        [
            [
                int(row.cutoff_week),
                row.variant,
                nfmt(row.observations),
                nfmt(row.silence_events),
                pfmt(row.prevalence * 100) + "%",
                nfmt(row.official_withdrawal_events_in_sample),
                nfmt(row.silence_and_official_withdrawal),
                nfmt(row.records_without_any_prior_activity),
            ]
            for row in silence_variants.itertuples()
        ],
    )
    riskset_exclusion_table = coverage.loc[
        coverage["target"].eq("Official withdrawal")
    ]
    official_coverage_text = markdown_table(
        [
            "k",
            "Risk set",
            "Исключено: недостаточный календарный горизонт",
            "Доступно для target",
            "Official withdrawal",
            "Prevalence",
        ],
        [
            [
                int(row.cutoff_week),
                nfmt(row.at_risk_at_cutoff),
                nfmt(row.excluded_for_incomplete_horizon),
                nfmt(row.evaluable_records),
                nfmt(row.events),
                pfmt(row.prevalence * 100) + "%",
            ]
            for row in riskset_exclusion_table.itertuples()
        ],
    )
    negative_date_impact_text = markdown_table(
        [
            "k",
            "Risk set",
            "Исключено: событие до cutoff",
            "Отрицательная дата: исключено как невалидная хронология",
            "Отрицательная дата: согласованное событие до cutoff",
            "Отрицательная дата: registration date missing",
            "Отрицательная дата, конфликт",
            "Исключено: невалидная дата всего",
            "Исключено: конфликт",
            "Исключено: registration date missing",
            "Ещё не зарегистрирован к cutoff",
            "Неполный календарный горизонт",
        ],
        [
            [
                int(row.cutoff_week),
                nfmt(row.at_risk_at_cutoff),
                nfmt(row.withdrawn_before_cutoff),
                nfmt(row.negative_unregistration_dates_excluded_as_invalid),
                nfmt(row.negative_unregistration_dates_excluded_before_cutoff),
                nfmt(
                    row.negative_unregistration_dates_with_missing_registration
                ),
                nfmt(row.negative_unregistration_conflicts),
                nfmt(row.excluded_invalid_unregistration_date),
                nfmt(row.excluded_conflict),
                nfmt(row.excluded_missing_registration_date),
                nfmt(row.not_registered_by_cutoff),
                nfmt(row.excluded_for_incomplete_horizon),
            ]
            for row in riskset_exclusion_table.itertuples()
        ],
    )

    final_report = [
        "# Финальные технические и методологические проверки OULAD",
        "",
        f"**Источник данных:** исходные CSV в `data/raw/`. **Воспроизводимый код:** [`02_methodology_audit.py`](../notebooks/02_methodology_audit.py).",
        "",
        "> Модели не обучались; ROC-AUC/PR-AUC не рассчитывались. Исходные CSV не изменялись. Внешняя полнота event log не выводится из наличия единичной записи.",
        "",
        "## 1. Полнота VLE-журнала",
        "",
        "`max_observed_vle_date` для course-presentation подтверждает только, что в таблице есть хотя бы одна строка с датой, достигшей этого значения. Это не доказывает, что для каждого студента и каждого дня сбор логов был полным, что в промежутке не было пропуска телеметрии, или что пустое окно означает истинный ноль кликов.",
        "",
        "Когортная max-date проверка сохранена как диагностическая колонка `vle_max_date_support` в `target_coverage_by_presentation.csv`. Она больше не используется как фильтр eligibility. Для фактического датасета все 22 course-presentation достигают max-date не ниже последнего дня всех проверяемых горизонтов, но это только cohort-level evidence и не подтверждение completeness.",
        "",
        "В `studentVle` `sum_click` положителен во всех строках; явных нулевых записей и отдельного coverage/ingestion indicator нет. Поэтому Silence следует описывать как «нет зарегистрированных кликов»; отличить это от отсутствия данных на уровне студента-дня имеющимися CSV нельзя.",
        "",
        "## 2. Границы длительности курса и дат",
        "",
        "Локальное описание OULAD [`OULAD.names`](../data/raw/OULAD.names) определяет `module_presentation_length` как длительность запуска в днях и указывает, что относительная дата старта равна 0. Оно **не формулирует явно**, заканчивается ли допустимая нумерация на `N-1` или на `N`. Фактический журнал разрешает эмпирическую проверку: во всех 22 запусках есть записи с `date=N`, а записей с `date>N` нет.",
        "",
        "Поэтому условие полного календарного горизонта оставлено как `module_presentation_length >= last_horizon_day` (`course_horizon`). Оно согласуется с фактически наблюдаемым конечным индексом `N`; менять его на `>` без отдельного подтверждения документацией нельзя. Таблица показывает наблюдаемые данные, а не утверждает, что документация задала включительность границы.",
        "",
        date_boundary_text,
        "",
        "Полная машинно-читаемая таблица: [`course_date_boundary_checks.csv`](course_date_boundary_checks.csv).",
        "",
        "## 3. Стабильность fingerprint по чанкам",
        "",
        f"`studentVle.csv` прочитан чанками: **{vle_stats['chunk_count']}** чанков; обнаружено **{len(vle_stats['dtype_signatures'])}** distinct dtype signature(s). Обычный fingerprint повторён с прежними `pd.util.hash_pandas_object(chunk, index=False)` и сравнен с fingerprint тех же шести исходных полей, прочитанных единообразно как строки. Затем совпавшие исходные поля проверены точным группированием в SQLite.",
        "",
        dtypes_text,
        "",
        hash_stability_text,
        "",
        "Итог: число точных повторов **не изменилось** при стабильном строковом представлении; membership duplicate rows совпал, а разных исходных строк с одним fingerprint не обнаружено. При текущей версии pandas типы столбцов не менялись между чанками. Подробность по dtype: [`studentVle_hash_stability.csv`](studentVle_hash_stability.csv); распределение точных повторов и логических ключей сохранено в CSV, перечисленных ниже.",
        "",
        "## 4. Silence: три варианта выборки",
        "",
        "- **A — все:** все записи в risk set с полным календарным горизонтом.",
        "- **B — prior activity:** вариант A и хотя бы один VLE-клик в любой момент `0 <= date < cutoff`.",
        "- **C — recent activity:** вариант A и хотя бы один VLE-клик в `[max(0, cutoff-14), cutoff)`. Это отдельный фильтр последних 14 дней; он не подменяется вариантом B.",
        "- Для каждого варианта `Silence` — отсутствие зарегистрированных кликов в следующих 28 днях. `Official events` — число официальных withdrawal событий в выбранном наборе; `Silence ∩ Official` — оба события в одном наблюдении. «Без prior activity» считается только до cutoff и не использует будущее.",
        "",
        "Точная временная конвенция: `c_k = 7k`; признаки используют только даты `0 <= d < c_k`, а outcome горизонт — `[c_k, c_k+28)`. В обозначениях `C_i(d)` для кликов студента i в день d:",
        "",
        "- `Y_silence(i,k) = 1[sum_{d=c_k}^{c_k+27} C_i(d) = 0]`; равен 0, если в окне зарегистрирован хотя бы один клик. Это отсутствие **записанных** кликов, не доказанное отсутствие учебной активности.",
        "- `Y_official(i,k) = 1[date_unregistration_i ∈ [c_k,c_k+28) AND final_result_i = Withdrawn]`; событие допускается только в risk set с известной датой регистрации, зарегистрированном не позже cutoff, без предшествующего withdrawal, конфликтной или невалидной даты, и при полном календарном горизонте курса.",
        "- `Withdrawn` с отсутствующей датой, конфликтные строки и unknown `date_registration` не получают отрицательную метку Official — они исключены из этого risk set. Missing date при non-Withdrawn код трактует как отсутствие зарегистрированного Official event по полевому описанию OULAD; это допущение требует подтверждения.",
        "- Для обоих исходов записи без полного календарного горизонта исключаются; все рассчитанные course-presentation проходят это календарное условие. Будущие VLE клики используются только для Silence outcome, не как признаки или отбор до cutoff.",
        "",
        "",
        silence_variant_text,
        "",
        "Полная таблица: [`silence_sampling_variants.csv`](silence_sampling_variants.csv). Варианты B/C используют только доступную до cutoff историю; отсутствие prior activity в A сохраняется как отдельная часть целевой популяции.",
        "Результаты A/B/C по каждому course-presentation: [`silence_sampling_variants_by_presentation.csv`](silence_sampling_variants_by_presentation.csv).",
        "",
        "## 5. Official withdrawal и отрицательные даты",
        "",
        f"Обнаружено **{nfmt(int(registrations['date_unregistration'].lt(0).sum()))}** отрицательных `date_unregistration`; **{nfmt(int((base['date_unregistration'].lt(0) & base['final_result'].eq('Withdrawn') & ~base['registration_conflict']).sum()))}** из них согласованы с `final_result=Withdrawn`, ещё **{nfmt(int((base['date_unregistration'].lt(0) & base['registration_conflict']).sum()))}** — конфликтуют с итогом. Для каждого cutoff показано, сколько таких записей считается уже отчисленными, сколько исключено из-за отсутствующей даты регистрации и сколько конфликтуют. Отрицательная дата не трактуется как future event; отсутствующие даты не восстанавливались.",
        "",
        "В OULAD.names указано: поле пусто для студентов, завершивших курс; для unregistered студентов `final_result` имеет значение Withdrawal. Это документационное основание для **предварительного** правила: missing date + non-Withdrawn трактовать как отсутствие зарегистрированного события лишь при полном follow-up и отсутствии иных конфликтов. Это не доказывает отсутствие события на уровне конкретной строки; 9 discordant rows показывают, что правило не выполняется без исключений. Подтвердить данное правило исследователю.",
        "",
        "Принятые в скрипте условия risk set и влияние отрицательных дат по каждому cutoff:",
        "",
        official_coverage_text,
        "",
        "Детализация Official withdrawal по всем course-presentation находится в [`target_coverage_by_presentation.csv`](target_coverage_by_presentation.csv); суммы по cutoff — в [`target_coverage_summary.csv`](target_coverage_summary.csv).",
        "",
        negative_date_impact_text,
        "",
        "Другие принятые правила: исключить 102 discordant registration/result rows, unknown `date_registration`, регистрации после cutoff, валидные withdrawal до cutoff и одну дату unregistration позже срока курса; не корректировать исходные поля; неполный горизонт определять по календарю курса. Календарная длина всех курсов достаточна для заданных cutoff.",
        "",
        "## 6. Повторные студенты: единицы счёта",
        "",
        f"В таблице **{nfmt(len(students))}** записей `studentInfo`, **{nfmt(students['id_student'].nunique())}** уникальных `id_student`, **{presentation_code_count}** уникальных кодов запуска (`code_presentation`), **{module_code_count}** курсов (`code_module`) и **{course_presentation_count}** пар курс–запуск.",
        "",
        "Число записей на человека — это не число повторных запусков: один студент может иметь несколько курсов в одном `code_presentation`. Следующая таблица отдельно показывает распределение количества записей, уникальных кодов запусков и курсов на id:",
        "",
        student_structure_text,
        "",
        f"Между 2013 и 2014 есть **{nfmt(len(cross_year_ids))}** общих id (**{pfmt(len(cross_year_ids) / ids_2014_all * 100)}%** уникальных студентов 2014). В split train=2013/test=2014 этим id соответствуют **{nfmt(repeated_2014_rows)}** тестовых cohort-строк. Один изоляционный вариант — сохранить 2014 строки в test и удалить из train все 2013 cohort-строки этих id (**{nfmt(repeated_2013_rows)}** строк); это purge меняет train-популяцию и должен сравниваться с обычным temporal split.",
        "",
        f"Студентов, встречающихся более чем в одном `code_module` внутри хотя бы одного `code_presentation`: **{nfmt(repeated_same_presentation_ids)} id_student**. Supporting counts: [`student_id_structure_distribution.csv`](student_id_structure_distribution.csv).",
        "",
        "## 7. Что подтверждено",
        "",
        "- pandas dtype signature `studentVle` одинаков на всех чанках; текущий и стабильный строковый fingerprint дают одинаковую принадлежность к duplicate rows, число повторов не изменилось.",
        "- Все проверенные точные повторы сопоставлены по шести исходным полям; fingerprint collision между различающимися строками не обнаружен.",
        "- Фактические значения `date=N` наблюдаются во всех 22 course-presentation, а `date>N` не встречается.",
        "- Все 102 конфликта даты/итога и отрицательные даты остаются неизменёнными; в risk set они исключаются по явно указанным правилам.",
        "- Coverage рассчитан на `k=2,4,6,8,12`; Silence варианты A/B/C раздельны и опираются только на доступность истории до cutoff для фильтрации.",
        "",
        "## 8. Что осталось допущением",
        "",
        "- Отсутствие строки VLE в периоде означает ноль зарегистрированных кликов, только если выгрузка событий полна. Индивидуальную полноту логирования подтвердить нельзя; `max_observed_vle_date` лишь cohort diagnostic.",
        "- Дата дня `N` эмпирически присутствует, но локальное описание не говорит однозначно, что интервал формально включает `N`; условие календарного горизонта оставлено по фактической границе.",
        "- Missing `date_unregistration` + non-Withdrawn интерпретируется по OULAD.names как отсутствие зарегистрированного отчисления, но требует подтверждения из-за выявленных конфликтов.",
        "- Отчисление в будущем горизонте не цензурирует Silence; обе метки могут совпадать. Competing-event трактовка не выбрана.",
        "",
        "## 9. Что требует решения исследователя",
        "",
        "- Подтвердить допустимость суммирования повторных `studentVle` строк с одним student-site-day ключом, особенно когда `sum_click` различается.",
        "- Утвердить финальную недельную конвенцию и сохранять ли календарную границу включительно по `N`.",
        "- Утвердить Silence как «нет записанных кликов» и принять допущение completeness либо запросить источник с capture/zero-event метаданными.",
        "- Выбрать primary Silence population: A, B или C; остальные сохранить как sensitivity варианты.",
        "- Утвердить, считать ли future Official withdrawal competing event для Silence.",
        "- Подтвердить provisional правило missing `date_unregistration` при non-Withdrawn; отдельно adjudicate 9 конфликтов, 93 WD без времени и одну дату вне длины курса.",
        "- Выбрать temporal-only или temporal+purge student split как основной протокол; оставить альтернативу в sensitivity analysis.",
        "",
        "## 10. Какие изменения внесены в код",
        "",
        "- Добавлены проверка стабильности dtype/fingerprint по чанкам и точное сравнение исходных полей без изменения CSV.",
        "- Добавлена course-presentation таблица границ `date` для всех 22 запусков; условие `>=` сохранено и документировано.",
        "- `max_observed_vle_date` переведён из eligibility-фильтра в диагностический показатель.",
        "- Добавлены независимые варианты Silence A/B/C и подсчёт overlap с Official withdrawal.",
        "- Добавлена разбивка Silence A/B/C по каждому course-presentation.",
        "- Добавлен разрез исключений из Official risk set, включая влияние отрицательных withdrawal dates.",
        "- Уточнена терминология student records, уникальных course codes, presentation codes и их пересечения.",
        "- Результаты можно воспроизвести без моделей: `python3 notebooks/02_methodology_audit.py`.",
        "",
    ]
    final_report_path = REPORTS / "oulad_final_design_checks.md"
    final_report_path.write_text("\n".join(final_report), encoding="utf-8")

    print(f"Report: {report_path}")
    print(f"Final design checks: {final_report_path}")
    print(f"Exact duplicate extras: {vle_stats['exact_duplicate_excess']}")
    print(f"Distinct-source fingerprint collision groups: {vle_stats['collision_groups']}")
    print(f"Cross-year repeated students: {len(cross_year_ids)}")
    print(f"Registration conflicts: {len(conflicts)}")
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
