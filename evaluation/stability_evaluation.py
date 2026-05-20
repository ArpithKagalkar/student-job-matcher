
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any


class StabilityEvaluator:
    
    DEFAULT_VEC_ORDER = ["tfidf", "w2v", "bert", "combo"]
    DEFAULT_SETTINGS = [
        {"setting_name": "semantic_only", "alpha_semantic": 1.0, "beta_domain": 0.0},
        {"setting_name": "semantic_plus_domain", "alpha_semantic": 0.6, "beta_domain": 0.4},
    ]
    DEFAULT_KS = [1, 3, 5, 10, 15, 20]
    DEFAULT_STUDENT_ID_CANDIDATES = ["id"]
    DEFAULT_STUDENT_TEXT_CANDIDATES = ["description"]
    DEFAULT_JOB_ID_CANDIDATES = ["job_id", "id"]

    #
    # deprecated approach, only one used
    # 
    DEFAULT_REDUCER_ATTR_CANDIDATES = [
        "reducers",
        "reducer_per_vec",
        "reducers_per_vec",
        "svd_models",
        "svd_per_vec",
        "pca_models",
        "pca_per_vec",
        "dim_reducers",
        "projection_models",
        "postprocessors",
        "embedding_transformers",
    ]

    def __init__(
        self,
        pipeline: Any,
        domain_model: Any,
        vec_names: Optional[List[str]] = None,
        settings: Optional[List[Dict[str, float]]] = None,
        ks: Optional[List[int]] = None,
        chunk_jobs: int = 5000,
        random_seed: int = 123,
    ):
        self.pipeline = pipeline
        self.domain_model = domain_model
        self.chunk_jobs = int(chunk_jobs)
        self.random_seed = int(random_seed)

        if vec_names is None:
            self.vec_names = [v for v in self.DEFAULT_VEC_ORDER if v in getattr(pipeline, "full_vectorizers", {})]
        else:
            self.vec_names = vec_names

        self.settings = settings if settings is not None else list(self.DEFAULT_SETTINGS)
        self.ks = ks if ks is not None else list(self.DEFAULT_KS)

        self._job_ids_cache: Dict[str, np.ndarray] = {}  

    @staticmethod
    def _pick_first_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def _get_student_text_col(self, df: pd.DataFrame) -> str:
        col = self._pick_first_col(df, self.DEFAULT_STUDENT_TEXT_CANDIDATES)
        if col is not None:
            return col

        idish = set(self.DEFAULT_STUDENT_ID_CANDIDATES)
        for c in df.columns:
            if c.lower() in idish:
                continue
            if df[c].dtype == object:
                return c

        return df.columns[0]

    def _get_student_id_col(self, df: pd.DataFrame) -> Optional[str]:
        return self._pick_first_col(df, self.DEFAULT_STUDENT_ID_CANDIDATES)

    def _get_job_id_col(self, df_jobs: pd.DataFrame) -> str:
        col = self._pick_first_col(df_jobs, self.DEFAULT_JOB_ID_CANDIDATES)
        return col if col is not None else "__row_index__"

    @staticmethod
    def _ensure_2d_dense(X) -> np.ndarray:
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X.astype(np.float32)

    @staticmethod
    def _l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(norms, eps)

    def _maybe_reduce_to_job_dim(self, vec_name: str, X: np.ndarray) -> np.ndarray:
        X = self._ensure_2d_dense(X)

        if not hasattr(self.pipeline, "embeddings") or vec_name not in self.pipeline.embeddings:
            return X

        target_dim = self._ensure_2d_dense(self.pipeline.embeddings[vec_name]).shape[1]
        if X.shape[1] == target_dim:
            return X

        candidates = []
        for attr in self.DEFAULT_REDUCER_ATTR_CANDIDATES:
            if hasattr(self.pipeline, attr):
                candidates.append(getattr(self.pipeline, attr))

        reducer = None

        for c in candidates:
            try:
                if isinstance(c, dict) and vec_name in c:
                    reducer = c[vec_name]
                    break
                if isinstance(c, (list, tuple)):
                    for t in c:
                        if hasattr(t, "transform"):
                            try:
                                Xt = t.transform(X)
                                Xt = self._ensure_2d_dense(Xt)
                                if Xt.shape[1] == target_dim:
                                    return Xt
                            except Exception:
                                pass
            except Exception:
                pass

        if reducer is not None and hasattr(reducer, "transform"):
            Xr = reducer.transform(X)
            Xr = self._ensure_2d_dense(Xr)
            if Xr.shape[1] != target_dim:
                raise ValueError(
                    f"[DimAlign] After reducer, got {Xr.shape[1]} dims but expected {target_dim} "
                    f"for vec='{vec_name}'."
                )
            return Xr

        raise ValueError(
            f"[DimAlign] Student embedding dim mismatch for vec='{vec_name}': "
            f"got {X.shape[1]} but jobs use {target_dim}. "
            f"Cannot find a fitted reducer on the pipeline to map student vectors into job space. "
            f"Add your reducer attribute name into DEFAULT_REDUCER_ATTR_CANDIDATES or expose a pipeline method "
            f"that embeds new texts into the final embedding space."
        )
    
    def _embed_texts(self, vec_name: str, texts: List[str]) -> np.ndarray:
        
        v = self.pipeline.full_vectorizers[vec_name]

        if hasattr(v, "transform"):
            text_col = getattr(v, "text_column", None)
            if text_col is None:
                raise AttributeError(
                    f"Vectorizer {vec_name} requires a DataFrame but has no 'text_column' attribute"
                )
            df_tmp = pd.DataFrame({text_col: texts})
            X_raw = v.transform(df_tmp)
            X_raw = self._ensure_2d_dense(X_raw)
            return self._maybe_reduce_to_job_dim(vec_name, X_raw)

        if hasattr(v, "encode"):
            X = v.encode(texts, show_progress_bar=False)
            X = self._ensure_2d_dense(X)
            return self._maybe_reduce_to_job_dim(vec_name, X)

        raise AttributeError(f"Vectorizer '{vec_name}' doesn't support transform() or encode().")

    def _compute_domain_scores(self, vec_name: str, X: np.ndarray) -> np.ndarray:
        Z = self.domain_model.decision_function(vec_name, X, model="svm")
        return self._ensure_2d_dense(Z)

    def _get_job_ids_for_vec(self, vec_name: str) -> np.ndarray:
        if vec_name in self._job_ids_cache:
            return self._job_ids_cache[vec_name]

        jobs_df = self.pipeline.jobs_df_per_vec[vec_name].copy()
        job_id_col = self._get_job_id_col(jobs_df)
        if job_id_col == "__row_index__":
            jobs_df["__row_index__"] = np.arange(len(jobs_df), dtype=int)

        job_ids = jobs_df[job_id_col].values
        self._job_ids_cache[vec_name] = job_ids
        return job_ids

    def _retrieve_topk_indices(
        self,
        vec_name: str,
        student_texts: List[str],
        alpha_semantic: float,
        beta_domain: float,
        k: int,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        
        X_jobs = self._ensure_2d_dense(self.pipeline.embeddings[vec_name])
        X_jobs_n = self._l2_normalize(X_jobs)

        Z_jobs = self._compute_domain_scores(vec_name, X_jobs)
        Z_jobs_n = self._l2_normalize(Z_jobs)

        X_stu = self._embed_texts(vec_name, student_texts)
        X_stu_n = self._l2_normalize(X_stu)

        Z_stu = self._compute_domain_scores(vec_name, X_stu)
        Z_stu_n = self._l2_normalize(Z_stu)

        n_students = X_stu_n.shape[0]
        n_jobs = X_jobs_n.shape[0]

        topk_indices: List[np.ndarray] = []

        chunk_jobs = self.chunk_jobs
        for i in range(n_students):
            best_scores = None
            best_idx = None

            for j0 in range(0, n_jobs, chunk_jobs):
                j1 = min(n_jobs, j0 + chunk_jobs)

                sem = (X_stu_n[i : i + 1] @ X_jobs_n[j0:j1].T).ravel()
                dom = (Z_stu_n[i : i + 1] @ Z_jobs_n[j0:j1].T).ravel()
                scores = alpha_semantic * sem + beta_domain * dom

                if best_scores is None:
                    if k >= (j1 - j0):
                        local_top = np.argsort(-scores)
                    else:
                        local_top = np.argpartition(-scores, k - 1)[:k]
                        local_top = local_top[np.argsort(-scores[local_top])]
                    best_scores = scores[local_top]
                    best_idx = (local_top + j0).astype(int)
                else:
                    cand_scores = np.concatenate([best_scores, scores])
                    cand_idx = np.concatenate([best_idx, np.arange(j0, j1, dtype=int)])
                    if k >= cand_scores.size:
                        keep = np.argsort(-cand_scores)
                    else:
                        keep = np.argpartition(-cand_scores, k - 1)[:k]
                        keep = keep[np.argsort(-cand_scores[keep])]
                    best_scores = cand_scores[keep]
                    best_idx = cand_idx[keep]

            topk_indices.append(best_idx)

        return topk_indices, X_stu_n, Z_stu_n

    @staticmethod
    def _overlap_metrics(a: List[Any], b: List[Any]) -> Dict[str, float]:
        A, B = set(a), set(b)
        inter = len(A & B)
        union = len(A | B) if len(A | B) > 0 else 1
        return {
            "overlap_count": float(inter),
            "jaccard": float(inter / union),
            "precision_of_A_in_B": float(inter / (len(A) if len(A) > 0 else 1)),
            "recall_of_A_in_B": float(inter / (len(B) if len(B) > 0 else 1)),
        }

    @staticmethod
    def _bootstrap_ci(x: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
        rng = np.random.default_rng(seed)
        x = np.asarray(x, dtype=float)
        n = x.size
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            sample = x[rng.integers(0, n, size=n)]
            boots[i] = np.mean(sample)
        lo = np.quantile(boots, alpha / 2)
        hi = np.quantile(boots, 1 - alpha / 2)
        return float(np.mean(x)), float(lo), float(hi)

    @staticmethod
    def _permutation_test_mean(x: np.ndarray, y: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        obs = np.mean(x) - np.mean(y)
        combined = np.concatenate([x, y])
        n_x = x.size
        count = 0
        for _ in range(n_perm):
            rng.shuffle(combined)
            xp = combined[:n_x]
            yp = combined[n_x:]
            diff = np.mean(xp) - np.mean(yp)
            if abs(diff) >= abs(obs):
                count += 1
        return float((count + 1) / (n_perm + 1))

    @staticmethod
    def _plot_and_save_hist(x: np.ndarray, title: str, xlabel: str, out_path: str, bins: int = 20):
        plt.figure()
        plt.hist(x, bins=bins)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.xlim(left=0)
        plt.ylim(bottom=0, top=40)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    @staticmethod
    def _plot_and_save_ecdf(x: np.ndarray, title: str, xlabel: str, out_path: str):
        x = np.sort(np.asarray(x, dtype=float))
        y = np.arange(1, x.size + 1) / x.size
        plt.figure()
        plt.plot(x, y)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("ECDF")
        plt.ylim(0, 1.01)
        plt.xlim(left=0)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    @staticmethod
    def _plot_k_grid(summary: pd.DataFrame, metric: str, out_path: str, title: str):
        plt.figure()
        for (vec, setting), grp in summary.groupby(["vec_name", "setting_name"], sort=False):
            grp = grp.sort_values("k")
            plt.plot(grp["k"].values, grp[metric].values, label=f"{vec} / {setting}")
        plt.title(title)
        plt.xlabel("k")
        plt.ylabel(metric)
        plt.xlim(left=0)
        plt.ylim(bottom=0)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
        
    def _load_and_align_students(
        self,
        path_a: str,
        path_b: str,
    ) -> Tuple[List[Any], List[str], List[str], str]:
        df_a = pd.read_csv(path_a)
        df_b = pd.read_csv(path_b)

        id_col_a = self._get_student_id_col(df_a)
        id_col_b = self._get_student_id_col(df_b)

        text_col_a = self._get_student_text_col(df_a)
        text_col_b = self._get_student_text_col(df_b)

        if id_col_a is not None and id_col_b is not None:
            df_a2 = df_a.rename(columns={id_col_a: "student_id"}).set_index("student_id")
            df_b2 = df_b.rename(columns={id_col_b: "student_id"}).set_index("student_id")
            common_ids = df_a2.index.intersection(df_b2.index)
            df_a2 = df_a2.loc[common_ids].reset_index()
            df_b2 = df_b2.loc[common_ids].reset_index()
            student_ids = df_a2["student_id"].tolist()
            texts_a = df_a2[text_col_a].astype(str).tolist()
            texts_b = df_b2[text_col_b].astype(str).tolist()
            return student_ids, texts_a, texts_b, "id"

        n = min(len(df_a), len(df_b))
        df_a2 = df_a.iloc[:n].copy()
        df_b2 = df_b.iloc[:n].copy()
        student_ids = list(range(n))
        texts_a = df_a2[text_col_a].astype(str).tolist()
        texts_b = df_b2[text_col_b].astype(str).tolist()
        return student_ids, texts_a, texts_b, "row_order"

    def run(
        self,
        path_a: str = "synthetic_student_validation_set.csv",
        path_b: str = "simillar_synthetic_student_validation_set.csv",
        out_dir: str = "artifacts/student_text_stability",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        os.makedirs(out_dir, exist_ok=True)

        student_ids, texts_a, texts_b, align_mode = self._load_and_align_students(path_a, path_b)

        results_rows: List[Dict[str, Any]] = []
        summary_rows: List[Dict[str, Any]] = []

        for vec_name in self.vec_names:
            job_ids = self._get_job_ids_for_vec(vec_name)

            for s in self.settings:
                setting_name = s["setting_name"]
                alpha_sem = float(s["alpha_semantic"])
                beta_dom = float(s["beta_domain"])

                k_max = max(self.ks)

                topk_a, X_a_n, Z_a_n = self._retrieve_topk_indices(
                    vec_name, texts_a, alpha_sem, beta_dom, k=k_max
                )
                topk_b, X_b_n, Z_b_n = self._retrieve_topk_indices(
                    vec_name, texts_b, alpha_sem, beta_dom, k=k_max
                )

                stu_sem_sim = np.sum(X_a_n * X_b_n, axis=1)
                stu_dom_sim = np.sum(Z_a_n * Z_b_n, axis=1)

                for k in self.ks:
                    overlaps = np.empty(len(student_ids), dtype=float)
                    jaccards = np.empty(len(student_ids), dtype=float)

                    for i, sid in enumerate(student_ids):
                        idx_a = topk_a[i][:k]
                        idx_b = topk_b[i][:k]

                        ids_a = job_ids[idx_a].tolist()
                        ids_b = job_ids[idx_b].tolist()

                        m = self._overlap_metrics(ids_a, ids_b)
                        overlaps[i] = m["overlap_count"]
                        jaccards[i] = m["jaccard"]

                        results_rows.append(
                            {
                                "student_id": sid,
                                "vec_name": vec_name,
                                "setting_name": setting_name,
                                "k": k,
                                "overlap_count": m["overlap_count"],
                                "jaccard": m["jaccard"],
                                "precision_of_A_in_B": m["precision_of_A_in_B"],
                                "recall_of_A_in_B": m["recall_of_A_in_B"],
                                "student_semantic_sim_A_vs_B": float(stu_sem_sim[i]),
                                "student_domain_sim_A_vs_B": float(stu_dom_sim[i]),
                                "retrieved_job_ids_A": json.dumps(ids_a),
                                "retrieved_job_ids_B": json.dumps(ids_b),
                            }
                        )

                    mean_ov, lo_ov, hi_ov = self._bootstrap_ci(overlaps, n_boot=5000, seed=0)
                    mean_j, lo_j, hi_j = self._bootstrap_ci(jaccards, n_boot=5000, seed=1)

                    
                    rng = np.random.default_rng(self.random_seed)
                    n_jobs = job_ids.shape[0]
                    rand_overlaps = np.empty(len(student_ids), dtype=float)
                    for i in range(len(student_ids)):
                        ra = rng.choice(n_jobs, size=k, replace=False)
                        rb = rng.choice(n_jobs, size=k, replace=False)
                        rand_overlaps[i] = self._overlap_metrics(job_ids[ra].tolist(), job_ids[rb].tolist())["overlap_count"]

                    p_perm = self._permutation_test_mean(overlaps, rand_overlaps, n_perm=10000, seed=42)

                    summary_rows.append(
                        {
                            "vec_name": vec_name,
                            "setting_name": setting_name,
                            "k": k,
                            "align_mode": align_mode,
                            "n_students": len(student_ids),
                            "mean_overlap": mean_ov,
                            "mean_overlap_ci_low": lo_ov,
                            "mean_overlap_ci_high": hi_ov,
                            "mean_jaccard": mean_j,
                            "mean_jaccard_ci_low": lo_j,
                            "mean_jaccard_ci_high": hi_j,
                            "mean_random_overlap": float(np.mean(rand_overlaps)),
                            "perm_pvalue_vs_random_overlap": float(p_perm),
                        }
                    )

                
                results_df_tmp = pd.DataFrame(results_rows)
                df_vs = results_df_tmp[
                    (results_df_tmp["vec_name"] == vec_name)
                    & (results_df_tmp["setting_name"] == setting_name)
                    & (results_df_tmp["k"] == max(self.ks))
                ].copy()

                self._plot_and_save_hist(
                    df_vs["overlap_count"].values,
                    title=f"Overlap count distribution (k={max(self.ks)}) — {vec_name} / {setting_name}",
                    xlabel="Number of identical retrieved jobs",
                    out_path=os.path.join(out_dir, f"hist_overlap_k{max(self.ks)}_{vec_name}_{setting_name}.png"),
                    bins=max(self.ks) + 1,
                )
                self._plot_and_save_ecdf(
                    df_vs["overlap_count"].values,
                    title=f"Overlap ECDF (k={max(self.ks)}) — {vec_name} / {setting_name}",
                    xlabel="Number of identical retrieved jobs",
                    out_path=os.path.join(out_dir, f"ecdf_overlap_k{max(self.ks)}_{vec_name}_{setting_name}.png"),
                )
                self._plot_and_save_hist(
                    df_vs["jaccard"].values,
                    title=f"Jaccard distribution (k={max(self.ks)}) — {vec_name} / {setting_name}",
                    xlabel="Jaccard(A,B)",
                    out_path=os.path.join(out_dir, f"hist_jaccard_k{max(self.ks)}_{vec_name}_{setting_name}.png"),
                    bins=20,
                )
                self._plot_and_save_ecdf(
                    df_vs["jaccard"].values,
                    title=f"Jaccard ECDF (k={max(self.ks)}) — {vec_name} / {setting_name}",
                    xlabel="Jaccard(A,B)",
                    out_path=os.path.join(out_dir, f"ecdf_jaccard_k{max(self.ks)}_{vec_name}_{setting_name}.png"),
                )

                plt.figure()
                plt.scatter(df_vs["student_semantic_sim_A_vs_B"].values, df_vs["overlap_count"].values)
                plt.title(f"Semantic sim (A vs B) vs overlap (k={max(self.ks)}) — {vec_name} / {setting_name}")
                plt.xlabel("cosine(student_embedding_A, student_embedding_B)")
                plt.ylabel("overlap_count")
                plt.xlim(left=0, right=1.01)
                plt.ylim(bottom=0, top=20.2)
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, f"scatter_semSim_vs_overlap_k{max(self.ks)}_{vec_name}_{setting_name}.png"), dpi=200)
                plt.close()

                plt.figure()
                plt.scatter(df_vs["student_domain_sim_A_vs_B"].values, df_vs["overlap_count"].values)
                plt.title(f"Domain sim (A vs B) vs overlap (k={max(self.ks)}) — {vec_name} / {setting_name}")
                plt.xlabel("cosine(domain_scores_A, domain_scores_B)")
                plt.ylabel("overlap_count")
                plt.xlim(left=0, right=1.01)
                plt.ylim(bottom=0, top=20.2)
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, f"scatter_domSim_vs_overlap_k{max(self.ks)}_{vec_name}_{setting_name}.png"), dpi=200)
                plt.close()

        results_df = pd.DataFrame(results_rows)
        summary_df = pd.DataFrame(summary_rows)

        results_path = os.path.join(out_dir, "per_student_overlap_metrics.csv")
        summary_path = os.path.join(out_dir, "summary_overlap_metrics.csv")
        results_df.to_csv(results_path, index=False)
        summary_df.to_csv(summary_path, index=False)

        self._plot_k_grid(
            summary_df,
            metric="mean_overlap",
            out_path=os.path.join(out_dir, "mean_overlap_vs_k.png"),
            title="Mean overlap vs k (bootstrap summarized)",
        )
        self._plot_k_grid(
            summary_df,
            metric="mean_jaccard",
            out_path=os.path.join(out_dir, "mean_jaccard_vs_k.png"),
            title="Mean Jaccard vs k (bootstrap summarized)",
        )

        print("\n" + "#" * 80)
        print("Student Text Stability / Retrieval Consistency")
        print("#" * 80)
        print(f"[INFO] Alignment mode: {summary_df['align_mode'].iloc[0] if len(summary_df) else 'unknown'}")
        with pd.option_context("display.max_rows", 500, "display.max_columns", 200, "display.width", 200):
            print(summary_df.sort_values(["vec_name", "setting_name", "k"]).to_string(index=False))

        print(f"\n[INFO] Wrote per-student metrics: {results_path}")
        print(f"[INFO] Wrote summary metrics:    {summary_path}")
        print(f"[INFO] Wrote plots into:        {out_dir}")

        return results_df, summary_df
