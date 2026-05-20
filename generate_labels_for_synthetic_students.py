import pandas as pd
import numpy as np
import re



WS_KEYWORDS = [
    "werkstudent", "werkstudentin", "working student",
    "studentische aushilfe", "student assistant",
    "intern", "praktikant", "trainee"
]

SENIOR_KEYWORDS = [
    "senior", "leiter", "lead", "manager", "head of",
    "director", "principal", "expert"
]

STOPWORDS = set([
    "and", "or", "the", "a", "an", "for", "of", "in", "im", "mit", "und",
    "der", "die", "das", "to", "with", "on", "at", "by", "from", "as",
    "is", "are", "be", "you", "we", "i", "your", "our",
    "mwd", "mfd", "fmd", "mwx", "all", "genders",
    "working", "werkstudent", "werkstudentin", "student", "students",
    "junior", "senior", "manager", "lead", "leiter", "head", "director",
    "principal", "expert"
])

MAJOR_TO_SOURCES = {
    "Accounting": ["Accounting"],
    "IT": ["IT"],
    "Engineering": ["Mech"],
    "Sales": ["Sales"],
    "Nursing": ["Nurse"],
    "Marketing": ["Content"],
    "Construction": ["Construction"],
}



def has_any(text_series: pd.Series, keywords) -> pd.Series:
    mask = pd.Series(False, index=text_series.index)
    for k in keywords:
        mask |= text_series.str.contains(k, case=False, na=False)
    return mask


def extract_tokens(text: str) -> set[str]:
    
    words = re.findall(r"[a-zA-ZäöüÄÖÜß]+", str(text).lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def build_student_tokens(students: pd.DataFrame) -> dict[int, set[str]]:
    tokens = {}
    for _, row in students.iterrows():
        sid = int(row["id"])
        stu_text = " ".join(
            [
                str(row.get("major", "")),
                str(row.get("dreamjob", "")),
                str(row.get("hardskill", "")),
                str(row.get("generalskill", "")),
                str(row.get("softskill", "")),
                str(row.get("description", "")),
            ]
        )
        tokens[sid] = extract_tokens(stu_text)
    return tokens


def build_job_tokens(jobs: pd.DataFrame) -> list[set[str]]:
    
    tokens = []
    for txt in jobs.get("main_text", "").fillna(""):
        tokens.append(extract_tokens(txt))
    return tokens


def label_for_student(
    stu_row: pd.Series,
    jobs: pd.DataFrame,
    jobs_tokens: list[set[str]],
    student_tokens: dict[int, set[str]],
    max_pos: int = 60,
    max_neg: int = 60,
) -> list[dict]:
    
    sid = int(stu_row["id"])
    major = stu_row["major"]
    stu_tokens = student_tokens[sid]

    domains = MAJOR_TO_SOURCES.get(major, [])
    if not domains:
        print(f"[WARN] No domain mapping for major '{major}', skipping student {sid}.")
        return []

    mask_dom = jobs["source"].isin(domains)
    pos_pool = jobs[mask_dom].copy()
    if pos_pool.empty:
        print(f"[WARN] No jobs found for major '{major}', skipping student {sid}.")
        return []

    pos_primary = pos_pool[pos_pool["is_ws_level"] & ~pos_pool["is_senior"]].copy()
    if pos_primary.empty:
        pos_primary = pos_pool[~pos_pool["is_senior"]].copy()
    if pos_primary.empty:
        pos_primary = pos_pool.copy()

    overlaps = []
    for idx in pos_primary.index:
        overlaps.append(len(stu_tokens & jobs_tokens[idx]))
    pos_primary = pos_primary.assign(overlap=overlaps)

    pos_primary = pos_primary.sort_values("overlap", ascending=False)

    pos_selected = pos_primary.head(max_pos)
    pos_job_indices = list(pos_selected["job_index"])
    neg_pool = jobs[~jobs["source"].isin(domains)].copy()
    neg_extra = jobs[mask_dom & jobs["is_senior"] & ~jobs["is_ws_level"]]
    neg_pool = pd.concat([neg_pool, neg_extra], ignore_index=True).drop_duplicates(
        subset=["job_index"]
    )

    neg_pool = neg_pool[~neg_pool["job_index"].isin(pos_job_indices)]

    neg_job_indices: list[int] = []
    if neg_pool.empty:
        print(f"[WARN] No negative pool for student {sid} (major {major}).")
    else:
        neg_overlaps = []
        for idx in neg_pool.index:
            neg_overlaps.append(len(stu_tokens & jobs_tokens[idx]))
        neg_pool = neg_pool.assign(overlap=neg_overlaps)

        neg_pool = neg_pool.sort_values("overlap", ascending=True)
        neg_selected = neg_pool.head(max_neg)
        neg_job_indices = list(neg_selected["job_index"])

    rows = []
    for jidx in pos_job_indices:
        rows.append({"student_id": sid, "job_index": int(jidx), "label": 1})
    for jidx in neg_job_indices:
        rows.append({"student_id": sid, "job_index": int(jidx), "label": 0})

    return rows



def main():
    students_path = "synthetic_students2.csv"
    jobs_path = "preprocessed_data_tfidf.csv"

    students = pd.read_csv(students_path)
    jobs = pd.read_csv(jobs_path) 

    for col in ["id", "major"]:
        if col not in students.columns:
            raise ValueError(
                f"{students_path} must contain column '{col}'. "
                f"Found: {list(students.columns)}"
            )

    required_job_cols = ["job_index", "source", "title", "description", "main_text"]
    for col in required_job_cols:
        if col not in jobs.columns:
            raise ValueError(
                f"{jobs_path} must contain column '{col}'. "
                f"Found: {list(jobs.columns)}"
            )

    jobs = jobs.copy()
    jobs["text_lower"] = (
        jobs["title"].fillna("").astype(str)
        + " "
        + jobs["description"].fillna("").astype(str)
        + " "
        + jobs["main_text"].fillna("").astype(str)
    ).str.lower()

    jobs["is_ws_level"] = has_any(jobs["text_lower"], WS_KEYWORDS)
    jobs["is_senior"] = has_any(jobs["text_lower"], SENIOR_KEYWORDS)

    student_tokens = build_student_tokens(students)
    job_tokens = build_job_tokens(jobs)

    max_students_per_major = 2
    n_pos_target = 60
    n_neg_target = 60

    label_rows: list[dict] = []

    for major in students["major"].unique():
        if major not in MAJOR_TO_SOURCES:
            print(f"[WARN] Major '{major}' not in MAJOR_TO_SOURCES mapping, skipping.")
            continue

        stu_major = (
            students[students["major"] == major]
            .sort_values("id")
            .head(max_students_per_major)
        )
        print(f"[INFO] Major '{major}': using students {stu_major['id'].tolist()}")

        for _, stu_row in stu_major.iterrows():
            rows = label_for_student(
                stu_row,
                jobs=jobs,
                jobs_tokens=job_tokens,
                student_tokens=student_tokens,
                max_pos=n_pos_target,
                max_neg=n_neg_target,
            )
            label_rows.extend(rows)

    labels_df = pd.DataFrame(label_rows)
    labels_df.to_csv("student_job_labels.csv", index=False)

    print(
        f"Wrote student_job_labels.csv with {len(labels_df)} rows, "
        f"{labels_df['student_id'].nunique()} students."
    )
    if not labels_df.empty:
        print(labels_df.head())


if __name__ == "__main__":
    main()
