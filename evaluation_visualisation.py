import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_DIR = "artifacts/"
OVERALL_CSV = os.path.join(IN_DIR, "summary_metrics.csv")
BY_CLASS_CSV = os.path.join(IN_DIR, "summary_metrics_by_class.csv")
SIG_CSV = os.path.join(IN_DIR, "significance_precision.csv")

PLOTS_DIR = os.path.join(IN_DIR, "plots")


def _ensure_exists(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}. Run export_csvs.py first (or fix paths).")


def plot_overall_macro_precision_grouped(overall_df: pd.DataFrame, out_path: str):
    df = overall_df.copy()

    df["macro_P"] = df["macro_P"].astype(float)
    df["vec_name"] = df["vec_name"].astype(str)
    df["setting"] = df["setting"].astype(str)

    preferred_order = ["tfidf", "w2v", "combo", "bert"]
    vecs = [v for v in preferred_order if v in df["vec_name"].unique()]
    
    vecs += [v for v in sorted(df["vec_name"].unique()) if v not in vecs]

    settings = sorted(df["setting"].unique().tolist())

    x = np.arange(len(vecs))
    width = 0.35 if len(settings) == 2 else 0.8 / max(1, len(settings))

    plt.figure(figsize=(10, 4))
    for i, sname in enumerate(settings):
        vals = []
        for v in vecs:
            sub = df[(df["vec_name"] == v) & (df["setting"] == sname)]
            vals.append(float(sub["macro_P"].iloc[0]) if len(sub) else np.nan)

        offset = (i - (len(settings) - 1) / 2) * width
        plt.bar(x + offset, vals, width=width, label=sname)

    k = int(df["k"].iloc[0]) if "k" in df.columns and len(df) else 10
    plt.xticks(x, vecs)
    plt.ylabel(f"Macro Precision@{k}")
    plt.title(f"Overall Macro Precision@{k} by Vectorizer & Eligibility Setting")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_delta_precision(overall_df: pd.DataFrame, out_path: str,
                         baseline_setting: str = "semantic_only",
                         variant_setting: str = "semantic_plus_domain"):
    df = overall_df.copy()
    df["macro_P"] = df["macro_P"].astype(float)
    df["vec_name"] = df["vec_name"].astype(str)
    df["setting"] = df["setting"].astype(str)

    preferred_order = ["tfidf", "w2v", "combo", "bert"]
    vecs = [v for v in preferred_order if v in df["vec_name"].unique()]
    vecs += [v for v in sorted(df["vec_name"].unique()) if v not in vecs]

    deltas = []
    for v in vecs:
        p_base = df[(df["vec_name"] == v) & (df["setting"] == baseline_setting)]["macro_P"]
        p_var = df[(df["vec_name"] == v) & (df["setting"] == variant_setting)]["macro_P"]
        if len(p_base) and len(p_var):
            deltas.append(float(p_var.iloc[0] - p_base.iloc[0]))
        else:
            deltas.append(np.nan)

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(vecs)), deltas)
    plt.xticks(np.arange(len(vecs)), vecs)
    plt.axhline(0.0)
    plt.ylabel("Δ Macro Precision@K")
    plt.title(f"Effect of Domain Signal: {variant_setting} − {baseline_setting}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_heatmap_precision_by_class_and_run(by_class_df: pd.DataFrame, out_path: str):
    df = by_class_df.copy()
    df["macro_P"] = df["macro_P"].astype(float)

    hm = df.pivot_table(index="student_class", columns="run_id", values="macro_P", aggfunc="mean")

    plt.figure(figsize=(12, 4 + 0.35 * len(hm.index)))
    plt.imshow(hm.values, aspect="auto")
    plt.yticks(np.arange(len(hm.index)), hm.index)
    plt.xticks(np.arange(len(hm.columns)), hm.columns, rotation=90)

    plt.colorbar(label="Macro Precision@K")
    plt.title("Macro Precision@K by Class and Run")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_top_significance(sig_df: pd.DataFrame, out_path: str, top_n: int = 10):
    df = sig_df.copy()
    df["p_permutation"] = df["p_permutation"].astype(float)

    df = df.sort_values("p_permutation").head(top_n)
    labels = [f"{a} vs {b}" for a, b in zip(df["run_a"], df["run_b"])]
    vals = -np.log10(np.clip(df["p_permutation"].values, 1e-300, 1.0))

    plt.figure(figsize=(11, 5))
    plt.bar(np.arange(len(df)), vals)
    plt.xticks(np.arange(len(df)), labels, rotation=60, ha="right")
    plt.ylabel("-log10(p_permutation)")
    plt.title(f"Top-{top_n} Most Significant Precision Differences (Permutation Test)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    _ensure_exists(OVERALL_CSV)
    _ensure_exists(BY_CLASS_CSV)
    _ensure_exists(SIG_CSV)

    overall_df = pd.read_csv(OVERALL_CSV)
    by_class_df = pd.read_csv(BY_CLASS_CSV)
    sig_df = pd.read_csv(SIG_CSV)

    plot_overall_macro_precision_grouped(
        overall_df,
        os.path.join(PLOTS_DIR, "overall_macro_precision_grouped.png"),
    )

    plot_delta_precision(
        overall_df,
        os.path.join(PLOTS_DIR, "delta_precision_plus_domain_minus_semantic_only.png"),
    )

    plot_heatmap_precision_by_class_and_run(
        by_class_df,
        os.path.join(PLOTS_DIR, "heatmap_precision_by_class_and_run.png"),
    )

    plot_top_significance(
        sig_df,
        os.path.join(PLOTS_DIR, "top10_significance_precision_perm.png"),
        top_n=10,
    )

    print("[OK] Saved plots to:", PLOTS_DIR)


if __name__ == "__main__":
    main()