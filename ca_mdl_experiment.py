import warnings
from typing import Tuple, Dict, Any, List
import numpy as np
from scipy.stats import wasserstein_distance, entropy, wilcoxon
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, f1_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def load_and_preprocess_data(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads 30D Breast Cancer Wisconsin data with 70/30 split and 5% rare malignant prevalence in t0."""
    data = load_breast_cancer()
    X, y = data.data, data.target
    y_bin = np.where(y == 0, 1, 0)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y_bin, test_size=0.30, random_state=seed, stratify=y_bin
    )

    idx_rare = np.where(y_train_full == 1)[0]
    idx_common = np.where(y_train_full == 0)[0]

    n_rare_target = max(3, int(round((0.05 / 0.95) * len(idx_common))))
    rng = np.random.default_rng(seed)
    idx_rare_selected = (
        rng.choice(idx_rare, size=n_rare_target, replace=False)
        if len(idx_rare) > n_rare_target
        else idx_rare
    )

    selected_indices = np.concatenate([idx_rare_selected, idx_common])
    rng.shuffle(selected_indices)
    return X_train_full[selected_indices], y_train_full[selected_indices], X_test, y_test


def _fit_best_gmm_bic(Xc: np.ndarray, seed: int) -> GaussianMixture:
    """Selects optimal Gaussian mixture cardinality k in {1..5} via minimum BIC."""
    nc = len(Xc)
    best_bic = np.inf
    best_gmm = None

    for k in range(1, 6):
        if nc < k + 1:
            break
        try:
            gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-5, random_state=seed)
            gmm.fit(Xc)
            bic = gmm.bic(Xc)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
        except Exception:
            continue

    if best_gmm is None:
        best_gmm = GaussianMixture(n_components=1, covariance_type="full", reg_covar=1e-4, random_state=seed)
        best_gmm.fit(Xc)

    return best_gmm


def fit_standard_mdl(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Recursive Standard MDL baseline without core anchoring."""
    classes = np.unique(y)
    synth_X_list = []
    total_n = len(X)

    for c in classes:
        Xc = X[y == c]
        nc = len(Xc)
        target_n = max(1, int(round(total_n * (nc / total_n))))
        if nc < 2:
            synth_X_list.append(np.repeat(Xc, target_n, axis=0))
            continue
        best_gmm = _fit_best_gmm_bic(Xc, seed)
        Xs, _ = best_gmm.sample(target_n)
        synth_X_list.append(Xs)

    X_synth = np.vstack(synth_X_list)
    nn = NearestNeighbors(n_neighbors=1).fit(X)
    _, indices = nn.kneighbors(X_synth)
    return X_synth, y[indices.flatten()]


def fit_kmeans_coreset(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Recursive K-Means++ coreset compression baseline."""
    classes = np.unique(y)
    synth_X_list, synth_y_list = [], []
    total_n = len(X)
    rng = np.random.default_rng(seed)

    for c in classes:
        Xc = X[y == c]
        nc = len(Xc)
        k = min(5, nc)
        kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xc)
        target_n = max(1, int(round(total_n * (nc / total_n))))
        assigned = rng.choice(len(kmeans.cluster_centers_), size=target_n)
        synth_X_list.append(kmeans.cluster_centers_[assigned])
        synth_y_list.append(np.full(target_n, c))

    return np.vstack(synth_X_list), np.concatenate(synth_y_list)


def fit_ca_mdl(
    X_curr: np.ndarray, y_curr: np.ndarray, X_t0: np.ndarray, y_t0: np.ndarray, seed: int, anchor_ratio: float = 0.15
) -> Tuple[np.ndarray, np.ndarray]:
    """Proposed Core-Anchored Minimum Description Length (CA-MDL)."""
    classes = np.unique(y_t0)
    synth_X_list, synth_y_list = [], []
    total_n = len(X_t0)
    rng = np.random.default_rng(seed)

    for c in classes:
        Xc_curr = X_curr[y_curr == c]
        Xc_t0 = X_t0[y_t0 == c]
        nc_t0 = len(Xc_t0)
        target_n = max(1, int(round(total_n * (nc_t0 / total_n))))

        if len(Xc_curr) < 2:
            Xc_curr = Xc_t0.copy()

        best_gmm = _fit_best_gmm_bic(Xc_curr, seed)
        Xs, _ = best_gmm.sample(target_n)

        anchor_size = max(1, int(round(anchor_ratio * nc_t0)))
        anchor_idx = rng.choice(nc_t0, size=min(anchor_size, nc_t0), replace=False)
        anchors = Xc_t0[anchor_idx]

        replace_count = min(len(anchors), len(Xs))
        Xs[:replace_count] = anchors[:replace_count]

        synth_X_list.append(Xs)
        synth_y_list.append(np.full(target_n, c))

    return np.vstack(synth_X_list), np.concatenate(synth_y_list)


def compute_metrics(
    X_t0: np.ndarray, X_synth: np.ndarray, y_synth: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, seed: int
) -> Dict[str, float]:
    w1_mean = float(np.mean([wasserstein_distance(X_t0[:, d], X_synth[:, d]) for d in range(X_t0.shape[1])]))

    ent_vals = []
    for d in range(X_synth.shape[1]):
        hist, _ = np.histogram(X_synth[:, d], bins=15, density=False)
        probs = hist / np.sum(hist)
        probs = probs[probs > 0]
        ent_vals.append(float(entropy(probs)))

    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(X_synth, y_synth)
    y_pred = clf.predict(X_test)

    return {
        "w1": w1_mean,
        "entropy": float(np.mean(ent_vals)),
        "minority_recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }


def run_simulation(seeds: List[int]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    methods = ["Standard MDL", "K-Means++", "CA-MDL"]
    generations = ["t0", "t1", "t2", "t3", "t4", "t5"]
    metrics_keys = ["w1", "entropy", "minority_recall", "macro_f1"]

    results = {m: {g: {k: [] for k in metrics_keys} for g in generations} for m in methods}
    raw_t5_data = {m: {k: [] for k in metrics_keys} for m in methods}

    for seed in seeds:
        X_t0, y_t0, X_test, y_test = load_and_preprocess_data(seed)
        current_data = {m: (X_t0.copy(), y_t0.copy()) for m in methods}

        for m in methods:
            m_metrics = compute_metrics(X_t0, *current_data[m], X_test, y_test, seed)
            for k in metrics_keys:
                results[m]["t0"][k].append(m_metrics[k])

        for gen_idx, g in enumerate(["t1", "t2", "t3", "t4", "t5"], start=1):
            for m in methods:
                X_curr, y_curr = current_data[m]
                if m == "Standard MDL":
                    X_next, y_next = fit_standard_mdl(X_curr, y_curr, seed + gen_idx * 100)
                elif m == "K-Means++":
                    X_next, y_next = fit_kmeans_coreset(X_curr, y_curr, seed + gen_idx * 100)
                else:
                    X_next, y_next = fit_ca_mdl(X_curr, y_curr, X_t0, y_t0, seed + gen_idx * 100)

                current_data[m] = (X_next, y_next)
                m_metrics = compute_metrics(X_t0, X_next, y_next, X_test, y_test, seed + gen_idx * 100)
                for k in metrics_keys:
                    results[m][g][k].append(m_metrics[k])
                    if g == "t5":
                        raw_t5_data[m][k].append(m_metrics[k])

    return results, raw_t5_data


def plot_figures(results: Dict[str, Any], seed: int = 42) -> None:
    """Generates and saves all three 300 DPI figures."""
    generations = ["t0", "t1", "t2", "t3", "t4", "t5"]
    x_pos = np.arange(len(generations))
    styles = {
        "Standard MDL": {"color": "#d62728", "marker": "o", "label": "Standard MDL"},
        "K-Means++": {"color": "#ff7f0e", "marker": "^", "label": "K-Means++"},
        "CA-MDL": {"color": "#1f77b4", "marker": "s", "label": "CA-MDL"},
    }

    # Figure 1: Multi-Metric Trajectories
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("w1", "1. Distributional Distortion (Mean 1-Wasserstein ↓)"),
        ("entropy", "2. Shannon Entropy Preservation (Nats ↑)"),
        ("minority_recall", "3. TSTR Minority Class Recall (Malignant ↑)"),
        ("macro_f1", "4. TSTR Overall Macro-F1 Score (↑)"),
    ]
    for ax, (metric, title) in zip(axes.flat, panels):
        for m, st in styles.items():
            means = [np.mean(results[m][g][metric]) for g in generations]
            stds = [np.std(results[m][g][metric]) for g in generations]
            ax.errorbar(x_pos, means, yerr=stds, fmt=f"-{st['marker']}", color=st["color"], label=st["label"], capsize=4, linewidth=2)
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(generations)
        ax.set_xlabel("Recursive Generation")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("fig1_tstr_trajectories.png", dpi=300)
    plt.close()

    # Figure 2: t5 Trade-Off Scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    for m, st in styles.items():
        r_m, r_s = np.mean(results[m]["t5"]["minority_recall"]), np.std(results[m]["t5"]["minority_recall"])
        f_m, f_s = np.mean(results[m]["t5"]["macro_f1"]), np.std(results[m]["t5"]["macro_f1"])
        ax.errorbar(r_m, f_m, xerr=r_s, yerr=f_s, fmt=st["marker"], color=st["color"], markersize=10, capsize=5, elinewidth=2, label=f"{st['label']} (t5)")
    ax.set_title("Generation t5 Trade-Off: Rare-Class Sensitivity vs. Macro-F1 (30D Real Data)", fontweight="bold")
    ax.set_xlabel("TSTR Minority Recall (Malignant Class)")
    ax.set_ylabel("TSTR Macro-F1 Score")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig2_t5_tradeoff_comparison.png", dpi=300)
    plt.close()

    # Figure 3: 2D PCA Manifold Projection
    X_t0, y_t0, _, _ = load_and_preprocess_data(seed)
    curr = {m: (X_t0.copy(), y_t0.copy()) for m in styles}
    for gen_idx in range(1, 6):
        curr["Standard MDL"] = fit_standard_mdl(*curr["Standard MDL"], seed + gen_idx * 100)
        curr["K-Means++"] = fit_kmeans_coreset(*curr["K-Means++"], seed + gen_idx * 100)
        curr["CA-MDL"] = fit_ca_mdl(*curr["CA-MDL"], X_t0, y_t0, seed + gen_idx * 100)

    scaler = StandardScaler().fit(X_t0)
    pca = PCA(n_components=2, random_state=seed).fit(scaler.transform(X_t0))
    pca_panels = [
        ("A. Real Baseline (t0)\nMajority & 5% Rare Malignant Tail", X_t0, y_t0),
        ("B. Standard MDL at t5\nTail Erosion & Variance Drift", *curr["Standard MDL"]),
        ("C. K-Means++ Coreset at t5\nSevere Mode Collapse (5 Centroids)", *curr["K-Means++"]),
        ("D. Proposed CA-MDL at t5\nManifold & Rare-Tail Support Preserved", *curr["CA-MDL"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (title, X_sub, y_sub) in zip(axes.flat, pca_panels):
        Z = pca.transform(scaler.transform(X_sub))
        ax.scatter(Z[y_sub == 0, 0], Z[y_sub == 0, 1], c="#64748b", alpha=0.45, s=28, label="Majority Class (Benign)")
        ax.scatter(Z[y_sub == 1, 0], Z[y_sub == 1, 1], c="#dc2626", edgecolors="black", linewidth=0.6, alpha=0.90, s=55, marker="D", label="Rare Class (Malignant, 5%)")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
        ax.set_xlim(-6, 12)
        ax.set_ylim(-6, 8)
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("fig3_pca_cluster_map.png", dpi=300)
    plt.close()


def main() -> None:
    seeds = list(range(42, 57))
    results, raw_t5_data = run_simulation(seeds)

    for m in ["Standard MDL", "K-Means++", "CA-MDL"]:
        print(f"\n>>> Method: {m}")
        for g in ["t0", "t1", "t2", "t3", "t4", "t5"]:
            w1_m, w1_s = np.mean(results[m][g]["w1"]), np.std(results[m][g]["w1"])
            en_m, en_s = np.mean(results[m][g]["entropy"]), np.std(results[m][g]["entropy"])
            rc_m, rc_s = np.mean(results[m][g]["minority_recall"]), np.std(results[m][g]["minority_recall"])
            f1_m, f1_s = np.mean(results[m][g]["macro_f1"]), np.std(results[m][g]["macro_f1"])
            print(f"  [{g}] W1: {w1_m:.4f} ({w1_s:.4f}) | Entropy: {en_m:.4f} ({en_s:.4f}) | Recall: {rc_m:.4f} ({rc_s:.4f}) | F1: {f1_m:.4f} ({f1_s:.4f})")

    print("\nPaired Wilcoxon Signed-Rank Tests at t5:")
    for metric in ["w1", "entropy", "minority_recall", "macro_f1"]:
        _, p_std = wilcoxon(raw_t5_data["CA-MDL"][metric], raw_t5_data["Standard MDL"][metric])
        _, p_km = wilcoxon(raw_t5_data["CA-MDL"][metric], raw_t5_data["K-Means++"][metric])
        print(f"  {metric}: p vs Standard MDL = {p_std:.6f} | p vs K-Means++ = {p_km:.6f}")

    plot_figures(results, seed=42)

if __name__ == "__main__":
    main()
