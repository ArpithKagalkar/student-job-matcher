
from typing import List
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from sklearn.discriminant_analysis import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from vectorization.base_test_vectorizer import BaseTextVectorizer


class NumericCategoricalEncoder(BaseEstimator, TransformerMixin):

    def __init__(self,
                 numeric_cols: List[str],
                 cat_cols: List[str]):
        self.numeric_cols = numeric_cols
        self.cat_cols = cat_cols

        self.numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        self.categorical_pipeline = OneHotEncoder(handle_unknown="ignore")

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", self.numeric_pipeline, numeric_cols),
                ("cat", self.categorical_pipeline, cat_cols),
            ],
            remainder="drop"
        )

    def fit(self, X: pd.DataFrame, y=None):
        self.preprocessor.fit(X)
        return self

    def transform(self, X: pd.DataFrame):
        return self.preprocessor.transform(X)


class FullFeatureVectorizer:

    def __init__(self,
                 text_column: str,
                 text_vectorizer: BaseTextVectorizer,
                 ):
        self.text_column = text_column
        self.text_vectorizer = text_vectorizer

    def fit(self, df: pd.DataFrame):
        texts = df[self.text_column].values
        self.text_vectorizer.fit(texts)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        texts = df[self.text_column].values
        text_vec = self.text_vectorizer.transform(texts)

        X = np.hstack([text_vec])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X
    

def _get_reducer(method: str, n_components: int = 2, random_state: int = 42):
    method = method.lower()
    if method == "pca":
        return PCA(n_components=n_components)
    elif method == "tsne":
        return TSNE(
            n_components=n_components,
            random_state=random_state,
            init="pca",
            learning_rate="auto",
        )
    elif method == "umap":
        return umap.UMAP(
            n_components=n_components,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown reduction method: {method!r}. Use 'pca', 'tsne', or 'umap'.")


def _to_dense(X):
    
    return X.toarray() if hasattr(X, "toarray") else X


def visualize_text_vectors(
    text_vectorizer,
    texts,
    labels=None,
    title="Text embedding space",
    method: str = "pca",
    random_state: int = 42,
):
   
    X = text_vectorizer.transform(texts)
    X = _to_dense(X)

    
    reducer = _get_reducer(method, n_components=2, random_state=random_state)
    X_2d = reducer.fit_transform(X)

   
    plt.figure(figsize=(8, 6))
    if labels is not None:
        unique_labels = np.unique(labels)
        for lab in unique_labels:
            mask = (labels == lab)
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=str(lab), alpha=0.7)
        plt.legend()
    else:
        plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.7)

    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.title(f"{title} ({method.upper()})")
    plt.tight_layout()
    plt.show()


def visualize_full_features(
    X,
    labels=None,
    method: str = "pca",
    random_state: int = 42,
):
    
    X = _to_dense(X)

   
    reducer = _get_reducer(method, n_components=2, random_state=random_state)
    X_2d = reducer.fit_transform(X)

   
    plt.figure(figsize=(8, 6))
    if labels is not None:
        unique_labels = np.unique(labels)
        for lab in unique_labels:
            mask = (labels == lab)
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=str(lab), alpha=0.7)
        plt.legend()
    else:
        plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.7)

    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.title(f"Full feature space ({method.upper()})")
    plt.tight_layout()
    plt.show()