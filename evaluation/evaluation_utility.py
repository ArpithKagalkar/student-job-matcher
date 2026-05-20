
from typing import Optional

import pandas as pd
import numpy as np


def safe_int_input(prompt: str, min_v: int, max_v: int) -> int:
    while True:
        try:
            s = input(prompt).strip()
            v = int(s)
            if v < min_v or v > max_v:
                print(f"Please enter an integer in [{min_v}, {max_v}].")
                continue
            return v
        except (ValueError, EOFError, KeyboardInterrupt):
            print(f"Please enter an integer in [{min_v}, {max_v}].")

def precision_at_k(rel_in_topk: int, k: int) -> float:
    return float(rel_in_topk) / float(k) if k > 0 else 0.0

def recall_at_k(rel_in_topk: int, total_relevant: Optional[int]) -> Optional[float]:
    if total_relevant is None:
        return None
    if total_relevant <= 0:
        return 0.0
    return float(rel_in_topk) / float(total_relevant)

def f1(p: float, r: float) -> float:
    if (p + r) == 0:
        return 0.0
    return 2.0 * p * r / (p + r)

def print_student_header(student_row: pd.Series):
    sid = student_row.get("id", student_row.get("student_id", ""))
    major = student_row.get("major", student_row.get("domain", ""))
    desc = student_row.get("description", "")
    print("\n" + "=" * 80)
    print(f"Synthetic student_id={sid}")
    if isinstance(major, str) and major.strip():
        print(major)
    if isinstance(desc, str) and desc.strip():
        print(desc)
    print("=" * 80)

def print_ranked_jobs(df_res: pd.DataFrame):
    cols = [
        "title",
        "company",
        "location",
        "source",
        "predicted_domain",
        "eligibility_score",
        "similarity_semantic",
        "similarity_domain",
    ]
    cols = [c for c in cols if c in df_res.columns]
    df_show = df_res[cols].copy() if cols else df_res.copy()
    df_show.insert(0, "rank", np.arange(1, len(df_show) + 1))
    print(df_show.to_string(index=False))


def paired_permutation_test(x: np.ndarray, y: np.ndarray, n_perm: int = 10000, seed: int = 7) -> float:

    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.shape == y.shape
    d = x - y
    obs = float(np.mean(d))
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=d.shape[0])
        perm_stat = float(np.mean(d * signs))
        if abs(perm_stat) >= abs(obs):
            count += 1
    return (count + 1) / (n_perm + 1)

def wilcoxon_signed_rank_pvalue(x: np.ndarray, y: np.ndarray) -> Optional[float]:

    try:
        from scipy.stats import wilcoxon  # type: ignore
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.shape[0] < 5:
            return None
        res = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return None

