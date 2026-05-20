
import os
from typing import Any, Dict, List, Optional, Tuple
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from classification.domain_supervised_model import DomainSupervisedModel
from custom_clustering.light_job_clustering_pipeline import LightJobClusteringPipeline
from eligibility.domain_aware_eligibility_scorer import DomainAwareEligibilityScorer
from eligibility.domain_eligibility_config import DomainEligibilityConfig
from evaluation.evaluation_utility import f1, paired_permutation_test, precision_at_k, print_ranked_jobs, print_student_header, recall_at_k, safe_int_input, wilcoxon_signed_rank_pvalue
from evaluation.run_spec import RunSpec


class RetrievalEvaluator:
    def __init__(
        self,
        pipeline: LightJobClusteringPipeline,
        domain_model: DomainSupervisedModel,
        students_df: pd.DataFrame,
        k_max: int = 10,
        visualize_similarity: bool = True,
        total_rel_col_candidates: Optional[List[str]] = None,
        class_col_candidates: Optional[List[str]] = None,
    ):
        self.pipeline = pipeline
        self.domain_model = domain_model
        self.students_df = students_df.reset_index(drop=True)
        self.k_max = int(k_max)
        self.visualize_similarity = bool(visualize_similarity)

        self.total_rel_col_candidates = total_rel_col_candidates or [
            "total_relevant",
            "num_relevant",
            "relevant_total",
            "relevant_count_total",
        ]
        self.class_col_candidates = class_col_candidates or [
            "major", "domain", "label", "class", "source"
        ]

        self.total_rel_col = next((c for c in self.total_rel_col_candidates if c in self.students_df.columns), None)
        self.class_col = next((c for c in self.class_col_candidates if c in self.students_df.columns), None)

        if self.total_rel_col is None:
            print("[INFO] No total-relevant column found in students CSV. "
                  "Recall@K will be reported only where possible (None otherwise).")
        else:
            print(f"[INFO] Using '{self.total_rel_col}' as total relevant column for Recall@K.")

        if self.class_col is None:
            print("[INFO] No class/major/domain column found in students CSV. "
                  "Class-based breakdown will fallback to 'ALL'.")
        else:
            print(f"[INFO] Using '{self.class_col}' as class column for class-based evaluation.")

    def _build_scorer(self, vec_name: str, elig_config: DomainEligibilityConfig) -> DomainAwareEligibilityScorer:
        
        if vec_name not in self.pipeline.full_vectorizers:
            raise KeyError(f"Vectorizer '{vec_name}' not found in pipeline.full_vectorizers. "
                           f"Available: {list(self.pipeline.full_vectorizers.keys())}")
        if vec_name not in self.pipeline.reducers:
            raise KeyError(f"Vectorizer '{vec_name}' not found in pipeline.reducers. "
                           f"Available: {list(self.pipeline.reducers.keys())}")
        if vec_name not in self.pipeline.embeddings:
            raise KeyError(f"Vectorizer '{vec_name}' not found in pipeline.embeddings. "
                           f"Available: {list(self.pipeline.embeddings.keys())}")

        full_vectorizer = self.pipeline.full_vectorizers[vec_name]
        reducer = self.pipeline.reducers[vec_name]
        X_jobs = self.pipeline.embeddings[vec_name]

        return DomainAwareEligibilityScorer(
            vec_name=vec_name,
            jobs_df_fe=self.pipeline.jobs_df_fe,
            full_vectorizer=full_vectorizer,
            reducer=reducer,
            fe_engineer=self.pipeline.fe_engineer,
            domain_model=self.domain_model,
            config=elig_config,
            X_jobs=X_jobs,
        )

    def run_interactive(
        self,
        run_specs: List[RunSpec],
        shared_judgment_across_runs: bool = False,
        save_judgments_csv: str = "judgments.csv",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        os.makedirs(os.path.dirname(save_judgments_csv) or ".", exist_ok=True)

        scorers: Dict[str, DomainAwareEligibilityScorer] = {}
        for rs in run_specs:
            elig_config = DomainEligibilityConfig(
                label_col=self.domain_model.config.label_col,
                alpha_semantic=rs.setting.alpha_semantic,
                beta_domain=rs.setting.beta_domain,
                hard_domain_filter=False,
                domain_model_variant="svm",
                verbose=False,
            )
            scorers[rs.run_id] = self._build_scorer(rs.vec_name, elig_config)

        rows: List[Dict[str, Any]] = []
        judgments_log: List[Dict[str, Any]] = []

        for student_idx, student_row in self.students_df.iterrows():
            print_student_header(student_row)
            student_df_single = student_row.to_frame().T

            student_id = student_row.get("id", student_row.get("student_id", student_idx))
            student_class = student_row.get(self.class_col, "ALL") if self.class_col else "ALL"

            total_rel = None
            if self.total_rel_col is not None:
                val = student_row.get(self.total_rel_col)
                if pd.notna(val):
                    try:
                        total_rel = int(val)
                    except Exception:
                        total_rel = None

            shared_r = None
            if shared_judgment_across_runs:
                first_run = run_specs[0].run_id
                df_res = scorers[first_run].rank_jobs_for_student(
                    student_df=student_df_single,
                    top_n=self.k_max,
                    visualize_similarity=self.visualize_similarity,
                )
                df_top = df_res.head(self.k_max).copy()
                print(f"\n--- RUN: {first_run} ---")
                print_ranked_jobs(df_top)
                shared_r = safe_int_input(f"\nEnter # of relevant jobs in the top {self.k_max} (0-{self.k_max}): ", 0, self.k_max)

            for rs in run_specs:
                run_id = rs.run_id

                if shared_judgment_across_runs:
                    r = int(shared_r)
                    judged_on = f"shared:{run_specs[0].run_id}"
                else:
                    df_res = scorers[run_id].rank_jobs_for_student(
                        student_df=student_df_single,
                        top_n=self.k_max,
                        visualize_similarity=self.visualize_similarity,
                    )
                    df_top = df_res.head(self.k_max).copy()
                    print(f"\n--- RUN: {run_id} ---")
                    print_ranked_jobs(df_top)
                    r = safe_int_input(f"\nEnter # of relevant jobs in the top {self.k_max} (0-{self.k_max}): ", 0, self.k_max)
                    judged_on = "per-run"

                p = precision_at_k(r, self.k_max)
                r_at_k = recall_at_k(r, total_rel)  # may be None
                r_for_f1 = r_at_k if r_at_k is not None else 0.0

                rows.append(
                    dict(
                        student_index=int(student_idx),
                        student_id=student_id,
                        student_class=student_class,
                        run_id=run_id,
                        vec_name=rs.vec_name,
                        setting=rs.setting.name,
                        k=self.k_max,
                        relevant_in_topk=int(r),
                        total_relevant=total_rel,
                        P_at_k=float(p),
                        R_at_k=(float(r_at_k) if r_at_k is not None else np.nan),
                        F1_at_k=float(f1(p, r_for_f1)),
                        judged_on=judged_on,
                    )
                )
                judgments_log.append(
                    dict(
                        student_index=int(student_idx),
                        student_id=student_id,
                        student_class=student_class,
                        run_id=run_id,
                        relevant_in_topk=int(r),
                        k=self.k_max,
                        total_relevant=total_rel,
                        judged_on=judged_on,
                    )
                )

        per_student_run_df = pd.DataFrame(rows)
        pd.DataFrame(judgments_log).to_csv(save_judgments_csv, index=False)
        print(f"\n[INFO] Saved judgments to: {save_judgments_csv}")

        summary_df = self.summarize(per_student_run_df)
        return per_student_run_df, summary_df

    def summarize(self, per_student_run_df: pd.DataFrame) -> pd.DataFrame:
        
        out_rows = []
        for run_id, g in per_student_run_df.groupby("run_id"):
            macro_p = float(g["P_at_k"].mean())
            macro_r = float(np.nanmean(g["R_at_k"].values))
            macro_f1 = float(g["F1_at_k"].mean())

            total_rel_retrieved = int(g["relevant_in_topk"].sum())
            total_retrieved = int(len(g) * int(g["k"].iloc[0]))
            micro_p = float(total_rel_retrieved / total_retrieved) if total_retrieved > 0 else 0.0

            if np.isnan(g["R_at_k"].values).any():
                micro_r = np.nan
            else:
                total_rel_all = int(g["total_relevant"].sum())
                micro_r = float(total_rel_retrieved / total_rel_all) if total_rel_all > 0 else 0.0

            out_rows.append(
                dict(
                    run_id=run_id,
                    vec_name=str(g["vec_name"].iloc[0]),
                    setting=str(g["setting"].iloc[0]),
                    k=int(g["k"].iloc[0]),
                    macro_P=macro_p,
                    macro_R=macro_r,
                    macro_F1=macro_f1,
                    micro_P=micro_p,
                    micro_R=micro_r,
                    n_students=int(len(g)),
                )
            )
        return pd.DataFrame(out_rows).sort_values(["vec_name", "setting"]).reset_index(drop=True)

    def summarize_by_class(self, per_student_run_df: pd.DataFrame) -> pd.DataFrame:
        out_rows = []
        for (run_id, student_class), g in per_student_run_df.groupby(["run_id", "student_class"]):
            macro_p = float(g["P_at_k"].mean())
            macro_r = float(np.nanmean(g["R_at_k"].values))
            macro_f1 = float(g["F1_at_k"].mean())
            out_rows.append(
                dict(
                    run_id=run_id,
                    vec_name=str(g["vec_name"].iloc[0]),
                    setting=str(g["setting"].iloc[0]),
                    student_class=str(student_class),
                    macro_P=macro_p,
                    macro_R=macro_r,
                    macro_F1=macro_f1,
                    n_students=int(len(g)),
                )
            )
        return pd.DataFrame(out_rows).sort_values(["student_class", "vec_name", "setting"]).reset_index(drop=True)

    def plot_bars(self, summary_df: pd.DataFrame, out_dir: str = "eval_plots"):
        os.makedirs(out_dir, exist_ok=True)

        plt.figure()
        x = np.arange(len(summary_df))
        plt.bar(x, summary_df["macro_P"].values)
        plt.xticks(x, summary_df["run_id"].values, rotation=45, ha="right")
        plt.ylabel(f"Macro Precision@{int(summary_df['k'].iloc[0])}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "macro_precision_at_k.png"), dpi=200)
        plt.close()

        plt.figure()
        plt.bar(x, np.nan_to_num(summary_df["macro_R"].values, nan=0.0))
        plt.xticks(x, summary_df["run_id"].values, rotation=45, ha="right")
        plt.ylabel(f"Macro Recall@{int(summary_df['k'].iloc[0])} (NaN->0 in plot)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "macro_recall_at_k.png"), dpi=200)
        plt.close()

        print(f"[INFO] Saved bar plots to: {out_dir}")

    def plot_pr_curve_by_k(
        self,
        per_student_run_df: pd.DataFrame,
        out_dir: str = "eval_plots",
    ):
        os.makedirs(out_dir, exist_ok=True)

        plt.figure()
        for run_id, g in per_student_run_df.groupby("run_id"):
            Kmax = int(g["k"].iloc[0])
            ks = np.arange(1, Kmax + 1)
            rK = g["relevant_in_topk"].values.astype(int)
            precisions = []
            recalls = []
            for k in ks:
                rel_at_k = np.minimum(rK, k)
                p_k = np.mean(rel_at_k / k)
                if np.isnan(g["R_at_k"].values).any():
                    r_k = np.nan
                else:
                    total_rel = g["total_relevant"].values.astype(int)
                    r_k = np.mean(rel_at_k / np.maximum(total_rel, 1))
                precisions.append(float(p_k))
                recalls.append(float(r_k) if not np.isnan(r_k) else np.nan)

            if np.all(np.isnan(recalls)):
                plt.plot(ks, precisions, label=f"{run_id} (P vs K)")
                plt.xlabel("K")
                plt.ylabel("Macro Precision@K (optimistic)")
            else:
                plt.plot(recalls, precisions, label=run_id)
                plt.xlabel("Macro Recall@K (optimistic)")
                plt.ylabel("Macro Precision@K (optimistic)")

        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pr_curve_optimistic_by_k.png"), dpi=200)
        plt.close()

        print(f"[INFO] Saved PR curve plot to: {out_dir}")

    def significance_tests(
        self,
        per_student_run_df: pd.DataFrame,
        metric_col: str = "P_at_k",
        n_perm: int = 10000,
    ) -> pd.DataFrame:
        
        runs = sorted(per_student_run_df["run_id"].unique().tolist())
        out = []

        pivot = per_student_run_df.pivot_table(index="student_id", columns="run_id", values=metric_col, aggfunc="mean")

        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                a = runs[i]
                b = runs[j]

                xa = pivot[a].values
                xb = pivot[b].values

                mask = ~np.isnan(xa) & ~np.isnan(xb)
                xa = xa[mask]
                xb = xb[mask]
                if xa.size < 5:
                    continue

                p_perm = paired_permutation_test(xa, xb, n_perm=n_perm, seed=7)
                p_w = wilcoxon_signed_rank_pvalue(xa, xb)

                diff = float(np.mean(xa - xb))
                out.append(
                    dict(
                        metric=metric_col,
                        run_a=a,
                        run_b=b,
                        mean_diff_a_minus_b=diff,
                        p_permutation=p_perm,
                        p_wilcoxon=(p_w if p_w is not None else np.nan),
                        n_pairs=int(xa.size),
                    )
                )

        return pd.DataFrame(out).sort_values(["metric", "p_permutation", "p_wilcoxon"], na_position="last").reset_index(drop=True)
