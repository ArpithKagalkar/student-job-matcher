
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from semisupervised_s3vm import build_embeddings_and_pair_dataset


def build_dataset_only():
    
    X_all, y_all, meta_df, bundle = build_embeddings_and_pair_dataset(
        jobs_path="preprocessed_data_tfidf.csv",
        students_path="synthetic_students2.csv",
        labels_path="student_job_labels.csv",
        n_components=200,
        n_unlabeled_per_student=200,
        random_state=42,
    )

    labeled_mask = (y_all != -1)
    X_labeled = X_all[labeled_mask]
    y_labeled = y_all[labeled_mask]

    return X_labeled, y_labeled, meta_df, bundle


def plot_job_embedding_space(bundle):
    jobs = bundle["jobs"]
    job_embs = bundle["job_embeddings"]  # shape (n_jobs, 200)

    pca = PCA(n_components=2, random_state=42)
    job_2d = pca.fit_transform(job_embs)

    df = pd.DataFrame(job_2d, columns=["pc1", "pc2"])
    df["source"] = jobs["source"].astype(str)

    plt.figure(figsize=(8, 6))
    for src in sorted(df["source"].unique()):
        mask = (df["source"] == src)
        plt.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            label=src,
            alpha=0.5,
            s=10,
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Job embedding space (PCA of 200D → 2D)")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_pair_space(X_labeled, y_labeled):
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_labeled)

    df = pd.DataFrame(X_2d, columns=["pc1", "pc2"])
    df["label"] = y_labeled

    plt.figure(figsize=(8, 6))
    for lab in [0, 1]:
        mask = (df["label"] == lab)
        plt.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            label=f"label={lab}",
            alpha=0.5,
            s=10,
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Student–Job pair space (labeled pairs, PCA)")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def main():
    X_labeled, y_labeled, meta_df, bundle = build_dataset_only()

    
    plot_job_embedding_space(bundle)

    
    plot_pair_space(X_labeled, y_labeled)


if __name__ == "__main__":
    main()
