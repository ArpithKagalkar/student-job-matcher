import numpy as np
from scipy.stats import chi2
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib.pyplot as plt

from classification.self_training_s3vm import SelfTrainingS3VM
from semisupervised_s3vm import build_embeddings_and_pair_dataset

RANDOM_STATE = 42

def mcnemar_p_value(y_true, pred_a, pred_b):
    a_correct = (pred_a == y_true)
    b_correct = (pred_b == y_true)
    n01 = int(np.sum(a_correct & ~b_correct))  
    n10 = int(np.sum(~a_correct & b_correct)) 
    if n01 + n10 == 0:
        return 1.0, n01, n10
    chi2_stat = (abs(n01 - n10) - 1)**2 / (n01 + n10) 
    p = float(chi2.sf(chi2_stat, df=1))
    return p, n01, n10

def paired_bootstrap_ci(delta, n_boot=5000, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    n = len(delta)
    boots = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boots.append(delta[idx].mean())
    boots = np.array(boots)
    lo = np.quantile(boots, alpha/2)
    hi = np.quantile(boots, 1 - alpha/2)
    return float(lo), float(hi)

def main():
    
    X_all, y_all, meta_df, bundle = build_embeddings_and_pair_dataset(
        jobs_path="preprocessed_data_tfidf.csv",
        students_path="synthetic_students2.csv",
        labels_path="student_job_labels.csv",
        n_components=200,
        n_unlabeled_per_student=200,
        random_state=RANDOM_STATE,
        text_vectorizer="tfidf_svd",
    )

    labeled_idx = np.where(y_all != -1)[0]
    y_l = y_all[labeled_idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    acc_base_list, acc_s3_list = [], []
    f1_base_list, f1_s3_list = [], []

    
    pred_base_all = np.empty_like(y_l)
    pred_s3_all = np.empty_like(y_l)

    for fold, (tr_rel, te_rel) in enumerate(skf.split(np.zeros_like(y_l), y_l), start=1):
        train_idx = labeled_idx[tr_rel]
        test_idx  = labeled_idx[te_rel]

        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_test,  y_test  = X_all[test_idx],  y_all[test_idx]

        
        base = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=RANDOM_STATE),
        )
        base.fit(X_train, y_train)
        pred_base = base.predict(X_test)

        y_ss = np.full_like(y_all, -1)
        y_ss[train_idx] = y_all[train_idx]

        s3vm = SelfTrainingS3VM(
            base_estimator=base,
            max_iter=20,
            add_per_iter=50,
            min_margin=0.5,
            verbose=False,
            random_state=RANDOM_STATE,
        )
        s3vm.fit(X_all, y_ss)
        pred_s3 = s3vm.predict(X_test)

        acc_base = accuracy_score(y_test, pred_base)
        acc_s3 = accuracy_score(y_test, pred_s3)
        f1_base = f1_score(y_test, pred_base, average="macro")
        f1_s3 = f1_score(y_test, pred_s3, average="macro")

        acc_base_list.append(acc_base)
        acc_s3_list.append(acc_s3)
        f1_base_list.append(f1_base)
        f1_s3_list.append(f1_s3)

        
        pred_base_all[te_rel] = pred_base
        pred_s3_all[te_rel] = pred_s3

        print(f"[Fold {fold}] acc_base={acc_base:.3f}, acc_s3={acc_s3:.3f}, f1_base={f1_base:.3f}, f1_s3={f1_s3:.3f}")

    
    acc_base_arr = np.array(acc_base_list)
    acc_s3_arr = np.array(acc_s3_list)
    f1_base_arr = np.array(f1_base_list)
    f1_s3_arr = np.array(f1_s3_list)

    print("\n=== Cross-val summary (mean ± std) ===")
    print(f"Baseline SVM  acc: {acc_base_arr.mean():.3f} ± {acc_base_arr.std():.3f}")
    print(f"S3VM          acc: {acc_s3_arr.mean():.3f} ± {acc_s3_arr.std():.3f}")
    print(f"Baseline SVM  F1 : {f1_base_arr.mean():.3f} ± {f1_base_arr.std():.3f}")
    print(f"S3VM          F1 : {f1_s3_arr.mean():.3f} ± {f1_s3_arr.std():.3f}")

    
    y_true_all = y_l
    delta = (pred_s3_all == y_true_all).astype(float) - (pred_base_all == y_true_all).astype(float)
    ci_lo, ci_hi = paired_bootstrap_ci(delta, n_boot=5000, seed=RANDOM_STATE)
    print(f"\nPaired bootstrap 95% CI for (Acc_S3VM - Acc_Base): [{ci_lo:.4f}, {ci_hi:.4f}]")

    
    p, n01, n10 = mcnemar_p_value(y_true_all, pred_base_all, pred_s3_all)
    print(f"McNemar test p-value: {p:.4g} (n01={n01}, n10={n10})")

        

   
    folds = np.arange(1, len(acc_base_arr) + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(folds, acc_base_arr, marker="o", label="Baseline SVM (acc)")
    plt.plot(folds, acc_s3_arr, marker="o", label="S3VM (acc)")
    plt.xlabel("Fold")
    plt.ylabel("Accuracy")
    plt.title("Fold-wise Accuracy (5-fold CV)")
    plt.xticks(folds)
    plt.legend()
    plt.tight_layout()
    plt.savefig("eval_fold_accuracy.png", dpi=200)
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(folds, f1_base_arr, marker="o", label="Baseline SVM (macro-F1)")
    plt.plot(folds, f1_s3_arr, marker="o", label="S3VM (macro-F1)")
    plt.xlabel("Fold")
    plt.ylabel("Macro-F1")
    plt.title("Fold-wise Macro-F1 (5-fold CV)")
    plt.xticks(folds)
    plt.legend()
    plt.tight_layout()
    plt.savefig("eval_fold_f1.png", dpi=200)
    plt.show()


    
    plt.figure(figsize=(6, 4))
    plt.boxplot([acc_base_arr, acc_s3_arr], labels=["Baseline SVM", "S3VM"])
    plt.ylabel("Accuracy")
    plt.title("Accuracy Distribution Across Folds")
    plt.tight_layout()
    plt.savefig("eval_accuracy_boxplot.png", dpi=200)
    plt.show()


    
    rng = np.random.RandomState(RANDOM_STATE)
    n = len(delta)
    boots = []
    for _ in range(5000):
        idx = rng.randint(0, n, size=n)
        boots.append(delta[idx].mean())
    boots = np.array(boots)

    plt.figure(figsize=(7, 4))
    plt.hist(boots, bins=40)
    plt.axvline(0.0, linestyle="--")
    plt.axvline(ci_lo, linestyle="--")
    plt.axvline(ci_hi, linestyle="--")
    plt.xlabel("Accuracy Difference (S3VM - Baseline)")
    plt.ylabel("Frequency")
    plt.title("Bootstrap Distribution of Accuracy Difference\n(dashed: 0 and 95% CI)")
    plt.tight_layout()
    plt.savefig("eval_bootstrap_delta_accuracy.png", dpi=200)
    plt.show()


    a_correct = (pred_base_all == y_true_all)
    b_correct = (pred_s3_all == y_true_all)
    both_correct = int(np.sum(a_correct & b_correct))
    base_only = int(np.sum(a_correct & ~b_correct))   # n01
    s3_only = int(np.sum(~a_correct & b_correct))     # n10
    both_wrong = int(np.sum(~a_correct & ~b_correct))

    table = np.array([[both_correct, base_only],
                    [s3_only,      both_wrong]])

    plt.figure(figsize=(5, 4))
    plt.imshow(table)
    plt.xticks([0, 1], ["S3 correct", "S3 wrong"])
    plt.yticks([0, 1], ["Base correct", "Base wrong"])
    plt.title(f"McNemar Contingency Table\np={p:.4g}")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(table[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig("eval_mcnemar_table.png", dpi=200)
    plt.show()




if __name__ == "__main__":
    main()
