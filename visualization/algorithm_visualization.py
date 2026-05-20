from typing import Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np


class MultiAlgorithmClusterVisualizer:

    @staticmethod
    def plot_side_by_side_clusters(
        embeddings: Dict[str, np.ndarray],
        cluster_labels: Dict[Tuple[str, str], np.ndarray],
        clusterer_name: str,
        title_prefix: str = "",
        sample_size: int = 2000,
    ) -> None:
        vec_names = sorted(list(embeddings.keys()))
        if not vec_names:
            print("[MultiAlgorithmClusterVisualizer] No embeddings to visualise.")
            return

        n_vec = len(vec_names)
        fig, axes = plt.subplots(
            1, n_vec, figsize=(5 * n_vec, 4), sharex=True, sharey=True
        )

        if n_vec == 1:
            axes = [axes]

        for ax, vec_name in zip(axes, vec_names):
            if (vec_name, clusterer_name) not in cluster_labels:
                ax.set_title(f"{vec_name} (no {clusterer_name} labels)")
                ax.axis("off")
                continue

            X_reduced = embeddings[vec_name]
            labels = cluster_labels[(vec_name, clusterer_name)]

            n_samples = X_reduced.shape[0]
            if n_samples > sample_size:
                idx = np.random.choice(n_samples, sample_size, replace=False)
                X_plot = X_reduced[idx]
                labels_plot = labels[idx]
            else:
                X_plot = X_reduced
                labels_plot = labels

            unique_labels = sorted(set(labels_plot))
            for lab in unique_labels:
                mask = labels_plot == lab
                name = f"Cluster {lab}" if lab != -1 else "Noise"
                ax.scatter(
                    X_plot[mask, 0],
                    X_plot[mask, 1],
                    s=10,
                    label=name,
                    alpha=0.7,
                )

            ax.set_title(f"{clusterer_name.upper()} - {vec_name}")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.legend(markerscale=1, fontsize=8)

        if not title_prefix:
            title_prefix = f"{clusterer_name.upper()} clusters by vectorizer"
        fig.suptitle(title_prefix)
        plt.tight_layout()
        plt.show()