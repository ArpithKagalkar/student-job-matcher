
from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from classification.self_training_s3vm import SelfTrainingS3VM
from semisupervised_s3vm import (
    build_embeddings_and_pair_dataset,
    rank_jobs_for_student,
)


def run_semisupervised_experiment():

    X_all, y_all, meta_df, bundle = build_embeddings_and_pair_dataset(
        jobs_path="preprocessed_data_tfidf.csv",
        students_path="synthetic_students2.csv",
        labels_path="student_job_labels.csv",
        n_components=200,
        n_unlabeled_per_student=200,
        random_state=42,
        text_vectorizer="combo",  # or "word2vec", "bert", "combo", "tfidf_svd"
    )
    
    labeled_mask = (y_all != -1)
    labeled_idx = np.where(labeled_mask)[0]  

    
    train_idx, test_idx = train_test_split(
        labeled_idx,
        test_size=0.25,
        stratify=y_all[labeled_idx],
        random_state=42,
    )

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test,  y_test  = X_all[test_idx],  y_all[test_idx]

   
    base_svm = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42)
    base_svm.fit(X_train, y_train)
    print("\n=== Supervised SVM baseline (labeled only) ===")
    print(classification_report(y_test, base_svm.predict(X_test), digits=3))

   
    y_all_ss = y_all.copy()
    y_all_ss[test_idx] = -1   

    s3vm = SelfTrainingS3VM(
        base_estimator=base_svm,
        max_iter=20,
        add_per_iter=50,
        min_margin=0.5,
        verbose=True,
        random_state=42,
    )

    s3vm.fit(X_all, y_all_ss)

    print("\n=== Semi-supervised S3VM (with unlabeled pairs) ===")
    print(classification_report(y_test, s3vm.predict(X_test), digits=3))

    return s3vm, bundle


def main() -> None:

    
    s3vm, bundle = run_semisupervised_experiment()

    
    example_student_ids = [16, 22, 35]  


    for sid in example_student_ids:
        try:
            top10 = rank_jobs_for_student(
                student_id=sid,
                s3vm=s3vm,
                bundle=bundle,
                top_k=10,
            )
        except ValueError as e:
            print(f"\n[WARN] Cannot rank jobs for student {sid}: {e}")
            continue

        print(f"\nTop 10 jobs for student {sid}:")
        
        print(top10.to_string(index=False))


if __name__ == "__main__":
    main()
