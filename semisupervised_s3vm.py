
from __future__ import annotations

from typing import Tuple, Dict, List, Any, Union

import numpy as np
import pandas as pd



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


from vectorization.tfidf_vectorizer import TfidfSVDVectorizer
from vectorization.base_test_vectorizer import BaseTextVectorizer



WS_KEYWORDS = [
    "werkstudent", "werkstudentin", "working student",
    "studentische aushilfe", "student assistant",
    "intern", "praktikant", "trainee",
]

SENIOR_KEYWORDS = [
    "senior", "leiter", "lead", "manager", "head of",
    "director", "principal", "expert",
]

MAJOR_TO_SOURCES = {
    "Accounting":   ["Accounting"],
    "IT":           ["IT"],
    "Engineering":  ["Mech"],
    "Sales":        ["Sales"],
    "Nursing":      ["Nurse"],
    "Marketing":    ["Content"],
    "Construction": ["Construction"],
}


def _has_any(text_series: pd.Series, keywords) -> pd.Series:
    mask = pd.Series(False, index=text_series.index)
    for k in keywords:
        mask |= text_series.str.contains(k, case=False, na=False)
    return mask


def _make_job_text(df_jobs: pd.DataFrame) -> pd.Series:

    if "main_text" in df_jobs.columns:
        base = df_jobs["main_text"].fillna("").astype(str)
    else:
        title = df_jobs.get("title", "").fillna("").astype(str)
        desc = df_jobs.get("description", "").fillna("").astype(str)
        base = title + " " + desc
    return base


def _make_student_text(df_students: pd.DataFrame) -> pd.Series:

    cols = []
    for name in ["major", "dreamjob", "hardskill", "generalskill", "softskill", "description"]:
        if name in df_students.columns:
            cols.append(df_students[name].fillna("").astype(str))
    if not cols:
        return pd.Series([""] * len(df_students), index=df_students.index)
    combined = cols[0]
    for c in cols[1:]:
        combined = combined + " " + c
    return combined



def _create_text_vectorizer(
    text_vectorizer: Union[str, BaseTextVectorizer],
    n_components: int,
    verbose: bool = True,
) -> BaseTextVectorizer:

    if isinstance(text_vectorizer, BaseTextVectorizer):
        return text_vectorizer

    name = str(text_vectorizer).lower()

    if name in ("tfidf", "tfidf_svd"):
        
        return TfidfSVDVectorizer(
            max_features=50_000,
            n_components=n_components,
            verbose=verbose,
        )

    if name == "word2vec":
        
        from vectorization.word2vec_vectorizer import Word2VecVectorizer
        return Word2VecVectorizer(verbose=verbose)

    if name == "bert":
        
        from vectorization.bert_vectorizer import BertSentenceVectorizer
        return BertSentenceVectorizer(verbose=verbose)


    if name == "sklearn_tfidf":
        
        class _SklearnTfidfSVD(BaseTextVectorizer):
            def __init__(self, n_components: int, verbose: bool = True):
                super().__init__(verbose=verbose)
                self.n_components = n_components
                self.tfidf = TfidfVectorizer(max_features=50_000, min_df=2)
                self.svd = TruncatedSVD(n_components=n_components, random_state=42)

    if name == "combo":


        from vectorization.custom_vectorizer import CombinedTextVectorizer

        vec_tfidf = _create_text_vectorizer("tfidf_svd", n_components=n_components, verbose=verbose)
        vec_bert = _create_text_vectorizer("bert", n_components=n_components, verbose=verbose)

 
        return CombinedTextVectorizer(
            vectorizers=[vec_tfidf, vec_bert],
            with_scaling=True,
            l2_normalize_output=True,
            verbose=verbose,
            pretrained=True,
        )


    raise ValueError(
        f"Unknown text_vectorizer '{text_vectorizer}'. "
        f"Supported: 'tfidf_svd', 'word2vec', 'bert', 'combo', "
        f"or a BaseTextVectorizer instance."
    )




def build_embeddings_and_pair_dataset(
    jobs_path: str = "preprocessed_data_tfidf.csv",
    students_path: str = "synthetic_students2.csv",
    labels_path: str = "student_job_labels.csv",
    n_components: int = 200,
    n_unlabeled_per_student: int = 200,
    random_state: int = 42,
    text_vectorizer: Union[str, BaseTextVectorizer] = "tfidf_svd",
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:

    rng = np.random.RandomState(random_state)

    
    jobs = pd.read_csv(jobs_path)
    if "job_index" not in jobs.columns:
        raise ValueError("jobs file must have a 'job_index' column.")

    
    jobs = jobs.copy()
    jobs["__text_lower"] = (
        _make_job_text(jobs)
        .fillna("")
        .astype(str)
        .str.lower()
    )
    jobs["is_ws_level"] = _has_any(jobs["__text_lower"], WS_KEYWORDS)
    jobs["is_senior"] = _has_any(jobs["__text_lower"], SENIOR_KEYWORDS)

    students = pd.read_csv(students_path)
    labels = pd.read_csv(labels_path)

    if "id" not in students.columns:
        raise ValueError("students file must have an 'id' column.")
    if "job_index" not in jobs.columns:
        raise ValueError("jobs file must have a 'job_index' column.")

    for col in ["student_id", "job_index", "label"]:
        if col not in labels.columns:
            raise ValueError(
                f"labels file must contain columns 'student_id', 'job_index', 'label'. "
                f"Found: {list(labels.columns)}"
            )

    labels = labels.copy()
    labels["student_id"] = labels["student_id"].astype(int)
    labels["job_index"] = labels["job_index"].astype(int)
    labels["label"] = labels["label"].astype(int)

    
    job_texts = _make_job_text(jobs)
    stu_texts = _make_student_text(students)

    
    corpus = list(job_texts) + list(stu_texts)
    vec = _create_text_vectorizer(text_vectorizer, n_components=n_components, verbose=True)
    vec.fit(corpus)

   
    job_embs = vec.transform(job_texts)   
    stu_embs = vec.transform(stu_texts)  

    
    job_idx_to_row = {
        int(j): i for i, j in enumerate(jobs["job_index"].astype(int).tolist())
    }
    stu_id_to_row = {
        int(s): i for i, s in enumerate(students["id"].astype(int).tolist())
    }

    
    def pair_feat(sid: int, jidx: int) -> np.ndarray:
        srow = stu_id_to_row.get(sid)
        jrow = job_idx_to_row.get(jidx)
        if srow is None or jrow is None:
            raise KeyError(f"sid {sid} or job_index {jidx} not found in mappings.")
        X_s = stu_embs[srow]
        X_j = job_embs[jrow]
        absdiff = np.abs(X_s - X_j)

        norm_s = np.linalg.norm(X_s)
        norm_j = np.linalg.norm(X_j)
        if norm_s == 0.0 or norm_j == 0.0:
            cos = 0.0
        else:
            cos = float(np.dot(X_s, X_j) / (norm_s * norm_j))

        return np.concatenate([X_s, X_j, absdiff, np.array([cos], dtype=float)])

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    meta_rows: List[Dict[str, Any]] = []

    
    for _, row in labels.iterrows():
        sid = int(row["student_id"])
        jidx = int(row["job_index"])
        lab = int(row["label"])

        try:
            feat = pair_feat(sid, jidx)
        except KeyError as e:
            print("Skipping labeled pair due to missing id:", e)
            continue

        X_list.append(feat)
        y_list.append(lab)
        meta_rows.append(
            {"student_id": sid, "job_index": jidx, "is_labeled": True}
        )

    
    all_job_indices = jobs["job_index"].astype(int).tolist()

    for sid in labels["student_id"].unique():
        labeled_jobs = set(
            labels[labels["student_id"] == sid]["job_index"].astype(int).tolist()
        )
        candidates = [j for j in all_job_indices if j not in labeled_jobs]
        if not candidates:
            continue

        k = min(n_unlabeled_per_student, len(candidates))
        sampled = rng.choice(candidates, size=k, replace=False)

        for jidx in sampled:
            try:
                feat = pair_feat(int(sid), int(jidx))
            except KeyError:
                continue
            X_list.append(feat)
            y_list.append(-1)
            meta_rows.append(
                {"student_id": int(sid), "job_index": int(jidx), "is_labeled": False}
            )

    X_all = np.vstack(X_list)
    y_all = np.array(y_list, dtype=int)
    meta_df = pd.DataFrame(meta_rows)

    
    bundle: Dict[str, Any] = {
        "jobs": jobs,
        "students": students,
        "job_embeddings": job_embs,
        "student_embeddings": stu_embs,
        "job_idx_to_row": job_idx_to_row,
        "stu_id_to_row": stu_id_to_row,
        "vectorizer": vec,
        "vectorizer_name": text_vectorizer if isinstance(text_vectorizer, str) else type(vec).__name__,
    }

    return X_all, y_all, meta_df, bundle



def rank_jobs_for_student(
    student_id: int,
    s3vm,
    bundle: Dict[str, Any],
    top_k: int = 10,
) -> pd.DataFrame:

    jobs = bundle["jobs"].copy()
    students = bundle["students"]
    job_embs = bundle["job_embeddings"]
    stu_embs = bundle["student_embeddings"]
    job_idx_to_row = bundle["job_idx_to_row"]
    stu_id_to_row = bundle["stu_id_to_row"]

    
    if student_id not in stu_id_to_row:
        raise ValueError(f"Student {student_id} not found in students data.")

    srow = stu_id_to_row[student_id]
    X_s = stu_embs[srow]

    stu_row = students[students["id"] == student_id]
    if stu_row.empty:
        raise ValueError(f"Student {student_id} not found in students dataframe.")
    major = str(stu_row.iloc[0]["major"])
    domains = MAJOR_TO_SOURCES.get(major, [])
    if not domains:
        
        domains = sorted(jobs["source"].dropna().unique())

    if "is_ws_level" not in jobs.columns or "is_senior" not in jobs.columns:
        jobs["__text_lower"] = (
            _make_job_text(jobs)
            .fillna("")
            .astype(str)
            .str.lower()
        )
        jobs["is_ws_level"] = _has_any(jobs["__text_lower"], WS_KEYWORDS)
        jobs["is_senior"] = _has_any(jobs["__text_lower"], SENIOR_KEYWORDS)

    
    mask_dom = jobs["source"].isin(domains)
    mask_ws = jobs["is_ws_level"]
    mask_not_senior = ~jobs["is_senior"]

    candidates = jobs[mask_dom & mask_ws & mask_not_senior].copy()

    if candidates.empty:
        
        candidates = jobs[mask_dom & ~jobs["is_senior"]].copy()
    if candidates.empty:
        
        candidates = jobs[mask_dom].copy()
    if candidates.empty:
        
        candidates = jobs.copy()


    def pair_feat_with_Xs(X_s_local: np.ndarray, jidx: int) -> np.ndarray:
        jrow = job_idx_to_row.get(jidx)
        if jrow is None:
            raise KeyError(f"job_index {jidx} not found.")
        X_j = job_embs[jrow]
        absdiff = np.abs(X_s_local - X_j)

        norm_s = np.linalg.norm(X_s_local)
        norm_j = np.linalg.norm(X_j)
        if norm_s == 0.0 or norm_j == 0.0:
            cos = 0.0
        else:
            cos = float(np.dot(X_s_local, X_j) / (norm_s * norm_j))

        return np.concatenate([X_s_local, X_j, absdiff, np.array([cos], dtype=float)])

    scores: List[Dict[str, Any]] = []
    for jidx in candidates["job_index"].astype(int).tolist():
        feat = pair_feat_with_Xs(X_s, jidx)
        score = float(s3vm.decision_function(feat.reshape(1, -1))[0])
        scores.append({"job_index": int(jidx), "score": score})

    scores_df = pd.DataFrame(scores)
    scores_df["pred_label"] = (scores_df["score"] >= 0).astype(int)

    scores_df = scores_df.sort_values("score", ascending=False).drop_duplicates(
        subset=["job_index"]
    )

    
    scores_df = scores_df.head(top_k)

    
    cols = ["job_index", "title", "company", "source"]
    cols = [c for c in cols if c in jobs.columns]
    jobs_small = jobs[cols]

    out = scores_df.merge(jobs_small, on="job_index", how="left")

    return out
