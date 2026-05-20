from typing import Dict, Optional
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import LinearSVC
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from classification.domain_model_config import DomainModelConfig
from visualization.pipeline_visualizer import PipelineVisualizer


class DomainSupervisedModel:
    def __init__(
        self,
        config: Optional[DomainModelConfig] = None,
        artifact_dir: str = "artifacts/domain_models",
        save_artifacts: bool = True,
        use_cached_models: bool = False,
    ) -> None:
        self.config = config or DomainModelConfig()
        self.artifact_dir = artifact_dir
        self.save_artifacts = save_artifacts
        self.use_cached_models = use_cached_models
        os.makedirs(self.artifact_dir, exist_ok=True)
        self.models_logreg_: Dict[str, LogisticRegression] = {}
        self.models_svm_: Dict[str, LinearSVC] = {}
        self.scalers_: Dict[str, StandardScaler] = {}
        self.label_names_: Optional[np.ndarray] = None

    def _paths(self, vec_name: str) -> Dict[str, str]:
        return {
            "scaler": os.path.join(self.artifact_dir, f"scaler_{vec_name}.joblib"),
            "logreg": os.path.join(self.artifact_dir, f"logreg_{vec_name}.joblib"),
            "svm": os.path.join(self.artifact_dir, f"svm_{vec_name}.joblib"),
            "labels": os.path.join(self.artifact_dir, "label_names.npy"),
        }

    def fit_for_all_vectorizers(
        self,
        embeddings_per_vec: Dict[str, np.ndarray],
        jobs_df_per_vec: Optional[Dict[str, pd.DataFrame]] = None,
        jobs_df_fe: Optional[pd.DataFrame] = None,
    ) -> "DomainSupervisedModel":

        self.label_names_ = None 

        for vec_name, X in embeddings_per_vec.items():

            paths = self._paths(vec_name)

            if self.use_cached_models and all(os.path.exists(paths[k]) for k in ["scaler", "logreg", "svm"]):
                if self.config.verbose:
                    print(f"[DomainSupervisedModel] loading cached scaler/logreg/svm for '{vec_name}'")

                self.scalers_[vec_name] = joblib.load(paths["scaler"])
                self.models_logreg_[vec_name] = joblib.load(paths["logreg"])
                self.models_svm_[vec_name] = joblib.load(paths["svm"])

               
                if os.path.exists(paths["labels"]):
                    self.label_names_ = np.load(paths["labels"], allow_pickle=True)

                continue

            if jobs_df_per_vec is not None:
                df = jobs_df_per_vec[vec_name]
            else:
                df = jobs_df_fe  # type: ignore[assignment]

            y = df[self.config.label_col].astype(str).values

            if self.config.verbose:
                print(
                    f"[DomainSupervisedModel] fitting classifiers for '{vec_name}' "
                    f"on matrix {X.shape} with labels from '{self.config.label_col}'"
                )

            
            labels_vec = np.unique(y)
            if self.label_names_ is None:
                self.label_names_ = labels_vec
            else:
                self.label_names_ = np.unique(
                    np.concatenate([self.label_names_, labels_vec])
                )

            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers_[vec_name] = scaler

            class_weight = "balanced" if self.config.use_class_weight_balanced else None

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, stratify=y
            )

            
            log_reg = LogisticRegression(
                C=self.config.C_logreg,
                max_iter=self.config.max_iter,
                multi_class="auto",
                n_jobs=-1,
                class_weight=class_weight,
            )

            log_reg.fit(X_tr, y_tr)
            self.models_logreg_[vec_name] = log_reg

            
            svm = LinearSVC(
                C=self.config.C_svm,
                max_iter=self.config.max_iter,
                class_weight=class_weight,
            )
            svm.fit(X_tr, y_tr)
            self.models_svm_[vec_name] = svm

            if self.config.verbose:
                for name, clf in [("LogReg", log_reg), ("SVM", svm)]:
                    y_pred = clf.predict(X_te)
                    print(
                        f"[DomainSupervisedModel] training results for "
                        f"'{vec_name}' ({name}):"
                    )
                    print(classification_report(y_te, y_pred))

                    cm = confusion_matrix(y_te, y_pred, labels=self.label_names_)
                    PipelineVisualizer.plot_confusion_matrix(
                        cm,
                        labels=self.label_names_,
                        title=f"domain confusion matrix ({vec_name}, {name})",
                    )

            log_reg.fit(X_scaled, y)
            self.models_logreg_[vec_name] = log_reg
            svm.fit(X_scaled, y)
            self.models_svm_[vec_name] = svm

            if self.save_artifacts:
                paths = self._paths(vec_name)
                joblib.dump(self.scalers_[vec_name], paths["scaler"])
                joblib.dump(self.models_logreg_[vec_name], paths["logreg"])
                joblib.dump(self.models_svm_[vec_name], paths["svm"])

                
                if self.label_names_ is not None:
                    np.save(paths["labels"], self.label_names_, allow_pickle=True)

                if self.config.verbose:
                    print(f"[DomainSupervisedModel] saved artifacts for '{vec_name}' -> {self.artifact_dir}")

        return self

    def _check_vec(self, vec_name: str):
        if vec_name not in self.scalers_:
            raise ValueError(
                f"Unknown vectorizer '{vec_name}'. "
                f"Available: {list(self.scalers_.keys())}"
            )

    def _scale(self, vec_name: str, X: np.ndarray) -> np.ndarray:
        self._check_vec(vec_name)
        return self.scalers_[vec_name].transform(X)

    def decision_function(
        self,
        vec_name: str,
        X: np.ndarray,
        model: str = "logreg",
    ) -> np.ndarray:
        
        X_scaled = self._scale(vec_name, X)
        if model == "logreg":
            clf = self.models_logreg_.get(vec_name)
        elif model == "svm":
            clf = self.models_svm_.get(vec_name)
        else:
            raise ValueError("model must be 'logreg' or 'svm'")

        if clf is None:
            raise ValueError(
                f"No domain model '{model}' found for vectorizer '{vec_name}'."
            )

        Z = clf.decision_function(X_scaled)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        return Z

    def predict(
        self,
        vec_name: str,
        X: np.ndarray,
        model: str = "logreg",
    ) -> np.ndarray:
        X_scaled = self._scale(vec_name, X)
        if model == "logreg":
            clf = self.models_logreg_.get(vec_name)
        elif model == "svm":
            clf = self.models_svm_.get(vec_name)
        else:
            raise ValueError("model must be 'logreg' or 'svm'")

        if clf is None:
            raise ValueError(
                f"No domain model '{model}' found for vectorizer '{vec_name}'."
            )
        return clf.predict(X_scaled)
    