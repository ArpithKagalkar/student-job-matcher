from typing import List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


class PipelineVisualizer:
    
    @staticmethod
    def get_token_stats_from_texts(texts: list[str]):
        tokenized = [t.split() for t in texts]
        lengths = [len(doc) for doc in tokenized]
        all_tokens = [tok for doc in tokenized for tok in doc]
        return all_tokens, lengths

    @staticmethod
    def plot_doc_length_hist(lengths, bins=50):
        plt.figure(figsize=(8, 4))
        plt.hist(lengths, bins=bins)
        plt.xlabel("number of tokens per document")
        plt.ylabel("fequency")
        plt.title("document length distribution")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_zipf(tokens, top_n: int = 5000):
        from collections import Counter
        counter = Counter(tokens)
        freqs = np.array(sorted(counter.values(), reverse=True))
        if top_n is not None:
            freqs = freqs[:top_n]
        ranks = np.arange(1, len(freqs) + 1)

        plt.figure(figsize=(6, 5))
        plt.loglog(ranks, freqs)
        plt.xlabel("rank (log)")
        plt.ylabel("frequency (log)")
        plt.title("Zipf-Plot of wordfrequencies")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_pca_variance(pca):
        var_ratio = pca.explained_variance_ratio_
        plt.figure(figsize=(8, 4))
        plt.bar(range(1, len(var_ratio) + 1), var_ratio)
        plt.xlabel("PCA-component")
        plt.ylabel("explained variance ratio")
        plt.title("explained variance of the PCA-components")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_clusters_2d(X_reduced: np.ndarray, labels: np.ndarray,
                         title: str, sample_size: int = 2000):
        n = X_reduced.shape[0]
        if n > sample_size:
            idx = np.random.choice(n, sample_size, replace=False)
            X_plot = X_reduced[idx]
            labels_plot = labels[idx]
        else:
            X_plot = X_reduced
            labels_plot = labels

        plt.figure(figsize=(8, 6))
        unique_labels = sorted(set(labels_plot))
        for lab in unique_labels:
            mask = labels_plot == lab
            name = f"Cluster {lab}" if lab != -1 else "Noise"
            plt.scatter(X_plot[mask, 0], X_plot[mask, 1], s=10, label=name)
        plt.xlabel("PCA 1")
        plt.ylabel("PCA 2")
        plt.title(title)
        plt.legend(markerscale=2)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_cluster_sizes(labels: np.ndarray, title: str):
        unique, counts = np.unique(labels, return_counts=True)
        plt.figure(figsize=(8, 4))
        plt.bar([str(u) for u in unique], counts)
        plt.xlabel("cluster ID")
        plt.ylabel("number of jobs")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_k_distance(X: np.ndarray, k: int = 5, sample_size: int = 5000):
        n = X.shape[0]
        if n > sample_size:
            idx = np.random.choice(n, sample_size, replace=False)
            X_sample = X[idx]
        else:
            X_sample = X

        nbrs = NearestNeighbors(n_neighbors=k).fit(X_sample)
        distances, _ = nbrs.kneighbors(X_sample)
        k_dist = np.sort(distances[:, k - 1])

        plt.figure(figsize=(8, 4))
        plt.plot(k_dist)
        plt.xlabel("points (sorted)")
        plt.ylabel(f"distance to {k}. neighbor")
        plt.title("k-distance-plot for DBSCAN eps-selection")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_feature_by_cluster(df: pd.DataFrame, cluster_col: str,
                                feature: str = "salary_mid"):
        df_ = df[df[cluster_col] != -1].copy()
        if feature not in df_.columns:
            print(f"feature {feature} not in data frame.")
            return

        clusters = sorted(df_[cluster_col].unique())
        plt.figure(figsize=(10, 4))
        for c in clusters:
            vals = df_.loc[df_[cluster_col] == c, feature].values
            plt.hist(vals, bins=20, alpha=0.5, label=f"cluster {c}")
        plt.xlabel(feature)
        plt.ylabel("frequency")
        plt.title(f"distibution of {feature} by {cluster_col}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_similarity_distribution(sims: np.ndarray, title: str):
        plt.figure(figsize=(8, 4))
        plt.hist(sims, bins=30)
        plt.xlabel("similarity")
        plt.ylabel("number of jobs")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_numeric_feature_cluster_heatmap(
        df: pd.DataFrame,
        cluster_col: str,
        numeric_features: List[str],
        title: str = "average values per cluster"
    ) -> None:
        # filter only for existing rows
        numeric_features = [f for f in numeric_features if f in df.columns]
        if cluster_col not in df.columns:
            print(f"[WARN] row {cluster_col} not in data frame")
            return
        if not numeric_features:
            print("[WARN] none of the stated numerical features was found in the dataframe")
            return

        df_ = df.copy()
        df_ = df_[df_[cluster_col] != -1]

        if df_.empty:
            print(f"[WARN] no data for {cluster_col} (all -1?).")
            return

        # Sicherstellen, dass alles numerisch ist
        for f in numeric_features:
            df_[f] = pd.to_numeric(df_[f], errors="coerce")

        group_means = df_.groupby(cluster_col)[numeric_features].mean().sort_index()
        if group_means.empty:
            print("[WARN] average cannot be calculated (only NaNs)")
            return

        fig, ax = plt.subplots(figsize=(1.6 * len(numeric_features) + 3,
                                        0.6 * len(group_means) + 3))
        im = ax.imshow(group_means.values, aspect="auto")

        
        ax.set_xticks(range(len(numeric_features)))
        ax.set_xticklabels(numeric_features, rotation=45, ha="right")
        ax.set_yticks(range(len(group_means.index)))
        ax.set_yticklabels([str(c) for c in group_means.index])
        ax.set_xlabel("feature")
        ax.set_ylabel("cluster")
        ax.set_title(title)

        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("average")

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_numeric_feature_boxplots_by_cluster(
        df: pd.DataFrame,
        cluster_col: str,
        numeric_features: List[str]
    ) -> None:
        numeric_features = [f for f in numeric_features if f in df.columns]
        if cluster_col not in df.columns:
            print(f"[WARN] column {cluster_col} not in data frame")
            return
        if not numeric_features:
            print("[WARN] non of the stated numerical features was found in the data frame")
            return

        df_ = df.copy()
        df_ = df_[df_[cluster_col] != -1]

        if df_.empty:
            print(f"[WARN] no data for {cluster_col} (all -1)")
            return

        n_features = len(numeric_features)
        fig, axes = plt.subplots(
            n_features, 1,
            figsize=(10, 3 * n_features),
            sharex=False
        )

        if n_features == 1:
            axes = [axes]

        clusters = sorted(df_[cluster_col].unique())

        for ax, feature in zip(axes, numeric_features):
            
            vals = pd.to_numeric(df_[feature], errors="coerce")
            df_clean = df_.copy()
            df_clean[feature] = vals
            df_clean = df_clean.dropna(subset=[feature])

            data_per_cluster = [
                df_clean.loc[df_clean[cluster_col] == c, feature].values
                for c in clusters
            ]

            ax.boxplot(data_per_cluster, labels=[str(c) for c in clusters], showfliers=False)
            ax.set_title(f"distribution of {feature} by {cluster_col}")
            ax.set_xlabel("cluster")
            ax.set_ylabel(feature)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_categorical_feature_by_cluster(
        df: pd.DataFrame,
        cluster_col: str,
        cat_feature: str,
        top_n: int = 10,
        normalize: bool = True
    ) -> None:
        if cluster_col not in df.columns:
            print(f"[WARN] column {cluster_col} not in data frame")
            return
        if cat_feature not in df.columns:
            print(f"[WARN] categorical feature {cat_feature} not in data frame")
            return

        df_ = df.copy()
        df_ = df_[df_[cluster_col] != -1]

        if df_.empty:
            print(f"[WARN] no data for {cluster_col} (all -1)")
            return

        top_cats = (
            df_[cat_feature]
            .astype(str)
            .value_counts()
            .head(top_n)
            .index
        )
        df_ = df_[df_[cat_feature].astype(str).isin(top_cats)]

        if df_.empty:
            print("[WARN] no data after filter on top categories")
            return

        ct = pd.crosstab(df_[cluster_col], df_[cat_feature].astype(str))

        if normalize:
            ct = ct.div(ct.sum(axis=1), axis=0)

        clusters = ct.index.tolist()
        categories = ct.columns.tolist()

        x = np.arange(len(clusters))
        width = 0.8 / len(categories)  

        fig, ax = plt.subplots(figsize=(10, 5))

        for i, cat in enumerate(categories):
            values = ct[cat].values
            ax.bar(x + i * width, values, width=width, label=str(cat))

        ax.set_xticks(x + width * (len(categories) - 1) / 2)
        ax.set_xticklabels([str(c) for c in clusters])
        ax.set_xlabel("cluster")
        ax.set_ylabel("portion" if normalize else "frequency")
        ax.set_title(f"distibution of {cat_feature} by {cluster_col}")
        ax.legend(title=cat_feature, bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_embedding_2d(X: np.ndarray, labels, title: str = "2D embedding") -> None:
        
        from sklearn.decomposition import PCA

        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X_2d = pca.fit_transform(X)
        else:
            X_2d = X

        labels = np.asarray(labels)
        unique_labels = np.unique(labels)

        plt.figure(figsize=(8, 6))
        for lab in unique_labels:
            mask = labels == lab
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], alpha=0.7, label=str(lab))
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray, labels, title: str = "Confusion matrix") -> None:
        
        import seaborn as sns  # optional dependency

        labels = list(labels)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            xticklabels=labels,
            yticklabels=labels,
            cmap="Blues",
        )
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(title)
        plt.tight_layout()
        plt.show()
