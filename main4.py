
import json
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

from classification.domain_model_config import DomainModelConfig
from classification.domain_supervised_model import DomainSupervisedModel
from custom_clustering.light_job_clustering_pipeline import LightJobClusteringPipeline
from eligibility.domain_aware_eligibility_scorer import DomainAwareEligibilityScorer
from eligibility.domain_eligibility_config import DomainEligibilityConfig
from evaluation.eligibility_setting import EligibilitySetting
from evaluation.retrieval_evaluator import RetrievalEvaluator
from evaluation.run_spec import RunSpec
from evaluation.stability_evaluation import StabilityEvaluator
from preprocessing.column_cleaner import ColumnCleaner



single_example_job_description = """
We are looking for strong **Java backend developers** to implement new features and maintain KAYAK’s world leading Search and Booking technology. We integrate with over 200 travel partners and link to over 500,000 hotels and 550 airlines. You will be an essential part of a high powered team that keeps all of this running smoothly – helping millions of people find the best hotels and the best ways to fly from A to B every day!
"""

def load_all_jobs() -> pd.DataFrame:
    df_acc_en = pd.read_csv("jobs-accountant-en1.csv")
    df_acc_en["source"] = "Accounting"
    df_acc_us = pd.read_csv("jobs-accountant-us.csv")
    df_acc_us["source"] = "Accounting"
    df_acc_combined = pd.concat([df_acc_en, df_acc_us], ignore_index=True)

    df_const_en = pd.read_csv("jobs-construction-en.csv")
    df_const_en["source"] = "Construction"
    df_const_us = pd.read_csv("jobs-construction-us.csv")
    df_const_us["source"] = "Construction"
    df_const_combined = pd.concat([df_const_en, df_const_us], ignore_index=True)

    df_cont_en = pd.read_csv("jobs-content-en.csv")
    df_cont_en["source"] = "Content"
    df_cont_us = pd.read_csv("jobs-content-us.csv")
    df_cont_us["source"] = "Content"
    df_cont_combined = pd.concat([df_cont_en, df_cont_us], ignore_index=True)

    df_cs_en = pd.read_csv("jobs-IT-en.csv")
    df_cs_en["source"] = "IT"
    df_cs_siz = pd.read_csv("jobs-IT-siz.csv")
    df_cs_siz["source"] = "IT"
    df_cs_combined = pd.concat([df_cs_en, df_cs_siz], ignore_index=True)

    df_mech_en = pd.read_csv("jobs-Mech-en.csv")
    df_mech_en["source"] = "Mech"
    df_mech_us = pd.read_csv("jobs-Mech-siz.csv")
    df_mech_us["source"] = "Mech"
    df_mech_combined = pd.concat([df_mech_en, df_mech_us], ignore_index=True)

    df_nurse_en = pd.read_csv("jobs-nurse-en.csv")
    df_nurse_en["source"] = "Nurse"
    df_nurse_us = pd.read_csv("jobs-nurse-us.csv")
    df_nurse_us["source"] = "Nurse"
    df_nurse_combined = pd.concat([df_nurse_en, df_nurse_us], ignore_index=True)

    df_sales_en = pd.read_csv("jobs-sales-en.csv")
    df_sales_en["source"] = "Sales"
    df_sales_us = pd.read_csv("jobs-sales-us.csv")
    df_sales_us["source"] = "Sales"
    df_sales_combined = pd.concat([df_sales_en, df_sales_us], ignore_index=True)

    df_raw = pd.concat(
        [df_acc_combined, df_const_combined, df_cont_combined, df_cs_combined, df_mech_combined, df_nurse_combined, df_sales_combined],
        axis=0,
        ignore_index=True,
        sort=False,
    )
    return df_raw



def build_models_and_pipeline(df_jobs: pd.DataFrame) -> Tuple[LightJobClusteringPipeline, DomainSupervisedModel]:
    USE_CACHED_PREPROCESSING = True
    USE_CACHED_MODELS = True

    pipeline = LightJobClusteringPipeline(
        use_cached_preprocessing=USE_CACHED_PREPROCESSING,
        use_cached_models=USE_CACHED_MODELS,
        save_artifacts=False,
        artifact_dir="artifacts",
        preprocessed_light_path="preprocessed_data_light.csv",
        preprocessed_tfidf_path="preprocessed_data_tfidf.csv",
    )

    pipeline.tfidf_preprocessor.debug_document(single_example_job_description)
    pipeline.fit(df_jobs)

    embeddings_per_vec = pipeline.embeddings
    jobs_df_per_vec = pipeline.jobs_df_per_vec

    domain_config = DomainModelConfig(
        label_col="source",
        C_logreg=1.0,
        C_svm=1.0,
        max_iter=2000,
        use_class_weight_balanced=True,
        verbose=True,
    )
    domain_model = DomainSupervisedModel(config=domain_config)
    domain_model.fit_for_all_vectorizers(
        embeddings_per_vec=embeddings_per_vec,
        jobs_df_per_vec=jobs_df_per_vec,
    )

    os.makedirs("artifacts", exist_ok=True)
    for vec_name, X in embeddings_per_vec.items():
        Z = domain_model.decision_function(vec_name, X, model="svm")
        XZ = np.hstack([X, Z])
        np.save(f"artifacts/embeddings_{vec_name}_semantic_plus_domain.npy", XZ)

    return pipeline, domain_model


def main():

    PRECISION_EVAL = False

    df_raw = load_all_jobs()
    cleaner = ColumnCleaner()
    df_jobs = cleaner.clean(df_raw)

    pipeline, domain_model = build_models_and_pipeline(df_jobs)

    students_df = pd.read_csv("synthetic_student_validation_set.csv")

    settings = [
        EligibilitySetting(name="semantic_only", alpha_semantic=1.0, beta_domain=0.0),
        EligibilitySetting(name="semantic_plus_domain", alpha_semantic=0.6, beta_domain=0.4),
    ]

    vec_names = [v for v in ["tfidf", "w2v", "combo", "bert"] if v in pipeline.full_vectorizers]

    if PRECISION_EVAL:
        run_specs = [RunSpec(vec_name=v, setting=s) for v in vec_names for s in settings]
        print("\n[INFO] Runs to evaluate:")
        for rs in run_specs:
            print(f"  - {rs.run_id}")

        evaluator = RetrievalEvaluator(
            pipeline=pipeline,
            domain_model=domain_model,
            students_df=students_df,
            k_max=10,
            visualize_similarity=True,
        )

        per_student_run_df, summary_df = evaluator.run_interactive(
            run_specs=run_specs,
            shared_judgment_across_runs=False,
            save_judgments_csv="artifacts/judgments.csv",
        )

        os.makedirs("artifacts", exist_ok=True)
        per_student_run_df.to_csv("artifacts/per_student_run_metrics.csv", index=False)
        summary_df.to_csv("artifacts/summary_metrics.csv", index=False)

        by_class_df = evaluator.summarize_by_class(per_student_run_df)
        by_class_df.to_csv("artifacts/summary_metrics_by_class.csv", index=False)

        print("\n" + "#" * 80)
        print("Summary (overall)")
        print("#" * 80)
        with pd.option_context("display.max_rows", 500, "display.max_columns", 200, "display.width", 200):
            print(summary_df.to_string(index=False))

        print("\n" + "#" * 80)
        print("Summary (by class)")
        print("#" * 80)
        with pd.option_context("display.max_rows", 500, "display.max_columns", 200, "display.width", 200):
            print(by_class_df.to_string(index=False))

        
        evaluator.plot_bars(summary_df, out_dir="artifacts/eval_plots")
        evaluator.plot_pr_curve_by_k(per_student_run_df, out_dir="artifacts/eval_plots")

        
        sig_p = evaluator.significance_tests(per_student_run_df, metric_col="P_at_k", n_perm=5000)
        sig_p.to_csv("artifacts/significance_precision.csv", index=False)

        print("\n" + "#" * 80)
        print("Significance tests (paired) on Precision@10")
        print("#" * 80)
        with pd.option_context("display.max_rows", 500, "display.max_columns", 200, "display.width", 200):
            print(sig_p.to_string(index=False))

        if not per_student_run_df["R_at_k"].isna().any():
            sig_r = evaluator.significance_tests(per_student_run_df, metric_col="R_at_k", n_perm=5000)
            sig_r.to_csv("artifacts/significance_recall.csv", index=False)
            print("\n" + "#" * 80)
            print("Significance tests (paired) on Recall@10")
            print("#" * 80)
            with pd.option_context("display.max_rows", 500, "display.max_columns", 200, "display.width", 200):
                print(sig_r.to_string(index=False))
        else:
            print("\n[INFO] Skipping significance tests on Recall@10 because Recall@10 contains NaNs.")

        print("\nDone.")

    stability = StabilityEvaluator(
        pipeline=pipeline,
        domain_model=domain_model,
        ks=[1, 3, 5, 10, 15, 20],   
        chunk_jobs=5000,            
    )

    results_df, summary_df = stability.run(
        path_a="synthetic_students2.csv",
        path_b="simillar_synthetic_students2.csv",
        out_dir="artifacts/student_text_stability",
    )



if __name__ == "__main__":
    main()
