from typing import Optional
import numpy as np
import pandas as pd
from classification.domain_supervised_model import DomainSupervisedModel
from eligibility.domain_eligibility_config import DomainEligibilityConfig
from preprocessing.job_feature_engineer import JobFeatureEngineer
from vectorization.embedding_reducer import EmbeddingReducer
from vectorization.full_feature_vectorizer import FullFeatureVectorizer
from visualization.pipeline_visualizer import PipelineVisualizer
from sklearn.metrics.pairwise import cosine_similarity

class DomainAwareEligibilityScorer:

    def __init__(
        self,
        vec_name: str,
        jobs_df_fe: pd.DataFrame,
        full_vectorizer: FullFeatureVectorizer,
        reducer: EmbeddingReducer,
        fe_engineer: JobFeatureEngineer,
        domain_model: DomainSupervisedModel,
        config: Optional[DomainEligibilityConfig] = None,
        X_jobs: np.ndarray | None = None,  
        Z_jobs: np.ndarray | None = None, 
    ) -> None:
        self.vec_name = vec_name
        self.jobs_df_fe = jobs_df_fe
        self.full_vectorizer = full_vectorizer
        self.reducer = reducer
        self.fe_engineer = fe_engineer
        self.domain_model = domain_model
        self.config = config or DomainEligibilityConfig(
            label_col=domain_model.config.label_col
        )

        self.domain_variant = self.config.domain_model_variant  # "logreg" or "svm"

       
        if X_jobs is not None:
            self.X_jobs = X_jobs
        else:
            self.X_jobs = self.reducer.transform(
                self.full_vectorizer.transform(self.jobs_df_fe)
            )
        if Z_jobs is not None:
            self.Z_jobs = Z_jobs
        else:
            self.Z_jobs = self.domain_model.decision_function(
                self.vec_name, self.X_jobs, model=self.domain_variant
            )

        self.XZ_jobs = np.hstack([self.X_jobs, self.Z_jobs])

        # cache predicted domain labels
        self.jobs_df_fe = self.jobs_df_fe.copy()
        self.jobs_df_fe["predicted_domain"] = self.domain_model.predict(
            self.vec_name, self.X_jobs, model=self.domain_variant
        )

    # some helpers
    def _encode_student(self, student_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """
        Encode a single-student DataFrame into:
          * X_s: semantic PCA embedding (1, d)
          * Z_s: domain-logit embedding (1, n_domains)
          * label_s: argmax predicted domain label (string)
        """
        if len(student_df) != 1:
            raise ValueError("student_df must contain exactly one row.")

        student_fe = self.fe_engineer.transform(student_df)
        X_full = self.full_vectorizer.transform(student_fe)
        X_s = self.reducer.transform(X_full)  # (1, d)
        Z_s = self.domain_model.decision_function(
            self.vec_name, X_s, model=self.domain_variant
        )
        y_s = self.domain_model.predict(
            self.vec_name, X_s, model=self.domain_variant
        )[0]
        XZ_s = np.hstack([X_s, Z_s])
        
        return X_s, Z_s, XZ_s, y_s

    
    def rank_jobs_for_student(
        self,
        student_df: pd.DataFrame,
        top_n: int = 20,
        visualize_similarity: bool = True,
    ) -> pd.DataFrame:
        """
        Compute eligibility scores for all jobs for a single student and
        return the top_n matches.
        """
        X_s, Z_s, XZ_s, y_s = self._encode_student(student_df)

       
        if self.config.hard_domain_filter:
            mask = self.jobs_df_fe["predicted_domain"] == y_s
        else:
            mask = np.ones(len(self.jobs_df_fe), dtype=bool)

        X_jobs = self.X_jobs[mask]
        Z_jobs = self.Z_jobs[mask]
        XZ_jobs = self.XZ_jobs[mask]
        df_sub = self.jobs_df_fe[mask].copy()

        # semantic similarity
        sim_sem = cosine_similarity(X_s, X_jobs)[0]

        # domain similarity
        sim_dom = cosine_similarity(Z_s, Z_jobs)[0]

        sim_xz = cosine_similarity(XZ_s, XZ_jobs)[0]

        # combined score
        alpha = self.config.alpha_semantic
        beta = self.config.beta_domain
        scores = alpha * sim_sem + beta * sim_dom

        df_sub["similarity_semantic"] = sim_sem
        df_sub["similarity_domain"] = sim_dom
        df_sub["eligibility_score"] = scores

        df_sorted = df_sub.sort_values("eligibility_score", ascending=False).head(top_n)

        if visualize_similarity:
            PipelineVisualizer.plot_similarity_distribution(
                scores,
                title=f"Eligibility score distribution ({self.vec_name})",
            )

        return df_sorted.reset_index(drop=True)
