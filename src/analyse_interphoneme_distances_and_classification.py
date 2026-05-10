from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)
from statsmodels.stats.contingency_tables import mcnemar


REPRESENTATIONS = [
    "acoustic",
    "whisper_layer6",
    "whisper_layer20",
    "xlsr_layer3",
    "xlsr_layer9",
    "xlsr_layer18",
]


def load_data():
    """
    Load acoustic token metadata and neural PCA-50 matrices.
    """
    acoustic = pd.read_csv(snakemake.input.acoustic_norm).reset_index(drop=True)

    neural = {
        "whisper_layer6": np.load(snakemake.input.whisper_layer6, allow_pickle=True)["X"],
        "whisper_layer20": np.load(snakemake.input.whisper_layer20, allow_pickle=True)["X"],
        "xlsr_layer3": np.load(snakemake.input.xlsr_layer3, allow_pickle=True)["X"],
        "xlsr_layer9": np.load(snakemake.input.xlsr_layer9, allow_pickle=True)["X"],
        "xlsr_layer18": np.load(snakemake.input.xlsr_layer18, allow_pickle=True)["X"],
    }

    for name, X in neural.items():
        if len(acoustic) != X.shape[0]:
            raise ValueError(
                f"{name}: acoustic rows = {len(acoustic)}, neural rows = {X.shape[0]}"
            )

    return acoustic, neural


def valid_phonemes(df, min_tokens):
    """
    Keep phonemes with enough tokens and valid acoustic F1/F2.
    """
    usable = df.dropna(subset=["phoneme_label", "F1_mid_lobanov", "F2_mid_lobanov"])

    counts = usable["phoneme_label"].value_counts()
    keep = counts[counts >= min_tokens].index.tolist()

    return sorted(keep)


def acoustic_matrix(df):
    """
    Acoustic feature matrix: F1/F2.
    """
    return df[["F1_mid_lobanov", "F2_mid_lobanov"]].to_numpy()


def cosine_distance_between_centroids(c1, c2):
    """
    Cosine distance = 1 - cosine similarity.
    """
    n1 = np.linalg.norm(c1)
    n2 = np.linalg.norm(c2)

    if n1 == 0 or n2 == 0:
        return np.nan

    return float(1.0 - np.dot(c1, c2) / (n1 * n2))


def compute_acoustic_centroids(df, phonemes):
    """
    Compute acoustic F1/F2 centroids for each phoneme.
    """
    rows = []

    for phoneme in phonemes:
        sub = df[df["phoneme_label"] == phoneme]
        X = acoustic_matrix(sub)
        X = X[~np.isnan(X).any(axis=1)]

        if len(X) == 0:
            continue

        rows.append({
            "phoneme_label": phoneme,
            "F1": X[:, 0].mean(),
            "F2": X[:, 1].mean(),
        })

    return pd.DataFrame(rows)


def pooled_covariance_acoustic(df, phonemes):
    """
    Compute pooled within-phoneme covariance matrix for acoustic F1/F2.
    """
    cov_sum = np.zeros((2, 2))
    total_df = 0

    for phoneme in phonemes:
        sub = df[df["phoneme_label"] == phoneme]
        X = acoustic_matrix(sub)
        X = X[~np.isnan(X).any(axis=1)]

        if len(X) < 2:
            continue

        cov = np.cov(X, rowvar=False)
        cov_sum += (len(X) - 1) * cov
        total_df += len(X) - 1

    pooled = cov_sum / total_df

    # Small regularisation in case covariance is close to singular.
    pooled += np.eye(2) * 1e-6

    return pooled


def acoustic_distance_tables(df, phonemes):
    """
    Compute acoustic Euclidean and Mahalanobis inter-phoneme distances.
    """
    centroids = compute_acoustic_centroids(df, phonemes)
    labels = centroids["phoneme_label"].tolist()
    C = centroids[["F1", "F2"]].to_numpy()

    pooled_cov = pooled_covariance_acoustic(df, phonemes)
    inv_cov = np.linalg.inv(pooled_cov)

    rows = []

    for i, p in enumerate(labels):
        for j, q in enumerate(labels):
            diff = C[i] - C[j]

            euclidean = float(np.sqrt(np.dot(diff, diff)))
            mahalanobis = float(np.sqrt(diff.T @ inv_cov @ diff))

            rows.append({
                "representation": "acoustic",
                "distance_type": "euclidean",
                "phoneme_1": p,
                "phoneme_2": q,
                "distance": euclidean,
            })

            rows.append({
                "representation": "acoustic",
                "distance_type": "mahalanobis",
                "phoneme_1": p,
                "phoneme_2": q,
                "distance": mahalanobis,
            })

    return pd.DataFrame(rows)


def neural_distance_table(tokens, X, representation, phonemes):
    """
    Compute cosine distances between per-phoneme neural centroids.
    """
    centroids = []
    labels = []

    for phoneme in phonemes:
        idx = tokens.index[tokens["phoneme_label"] == phoneme].to_numpy()

        if len(idx) == 0:
            continue

        centroid = X[idx].mean(axis=0)

        centroids.append(centroid)
        labels.append(phoneme)

    centroids = np.vstack(centroids)

    rows = []

    for i, p in enumerate(labels):
        for j, q in enumerate(labels):
            dist = cosine_distance_between_centroids(centroids[i], centroids[j])

            rows.append({
                "representation": representation,
                "distance_type": "cosine",
                "phoneme_1": p,
                "phoneme_2": q,
                "distance": dist,
            })

    return pd.DataFrame(rows)


def matrix_from_long(distance_table, representation, distance_type):
    """
    Convert long-format distance table into square matrix.
    """
    sub = distance_table[
        (distance_table["representation"] == representation)
        & (distance_table["distance_type"] == distance_type)
    ]

    matrix = sub.pivot(
        index="phoneme_1",
        columns="phoneme_2",
        values="distance",
    )

    labels = sorted(set(matrix.index).intersection(set(matrix.columns)))
    matrix = matrix.loc[labels, labels]

    return matrix


def mantel_rank_correlation(matrix_a, matrix_b):
    """
    Spearman rank correlation between upper triangles of two distance matrices.
    """
    labels = sorted(set(matrix_a.index).intersection(set(matrix_b.index)))

    A = matrix_a.loc[labels, labels].to_numpy()
    B = matrix_b.loc[labels, labels].to_numpy()

    iu = np.triu_indices_from(A, k=1)

    a_vec = A[iu]
    b_vec = B[iu]

    valid = ~np.isnan(a_vec) & ~np.isnan(b_vec)

    r, p = spearmanr(a_vec[valid], b_vec[valid])

    return float(r), float(p), int(valid.sum())


def compute_mantel_table(distance_table):
    """
    Compare acoustic, Whisper, and XLS-R inter-phoneme distance matrices.
    """
    matrices = {
        "acoustic_euclidean": matrix_from_long(distance_table, "acoustic", "euclidean"),
        "acoustic_mahalanobis": matrix_from_long(distance_table, "acoustic", "mahalanobis"),
        "whisper_layer6": matrix_from_long(distance_table, "whisper_layer6", "cosine"),
        "whisper_layer20": matrix_from_long(distance_table, "whisper_layer20", "cosine"),
        "xlsr_layer3": matrix_from_long(distance_table, "xlsr_layer3", "cosine"),
        "xlsr_layer9": matrix_from_long(distance_table, "xlsr_layer9", "cosine"),
        "xlsr_layer18": matrix_from_long(distance_table, "xlsr_layer18", "cosine"),
    }

    comparisons = [
        ("acoustic_euclidean", "whisper_layer6"),
        ("acoustic_euclidean", "whisper_layer20"),
        ("acoustic_euclidean", "xlsr_layer3"),
        ("acoustic_euclidean", "xlsr_layer9"),
        ("acoustic_euclidean", "xlsr_layer18"),
        ("acoustic_mahalanobis", "whisper_layer6"),
        ("acoustic_mahalanobis", "whisper_layer20"),
        ("acoustic_mahalanobis", "xlsr_layer3"),
        ("acoustic_mahalanobis", "xlsr_layer9"),
        ("acoustic_mahalanobis", "xlsr_layer18"),
        ("whisper_layer6", "xlsr_layer3"),
        ("whisper_layer6", "xlsr_layer9"),
        ("whisper_layer6", "xlsr_layer18"),
        ("whisper_layer20", "xlsr_layer3"),
        ("whisper_layer20", "xlsr_layer9"),
        ("whisper_layer20", "xlsr_layer18"),
    ]

    rows = []

    for a, b in comparisons:
        r, p, n_pairs = mantel_rank_correlation(matrices[a], matrices[b])

        rows.append({
            "matrix_1": a,
            "matrix_2": b,
            "mantel_spearman_r": r,
            "p_value": p,
            "n_phoneme_pairs": n_pairs,
        })

    return pd.DataFrame(rows)


def acoustic_distance_for_pair(df, p, q, distance_type):
    """
    Acoustic distance for one phoneme pair.
    """
    sub = df[df["phoneme_label"].isin([p, q])].dropna(
        subset=["F1_mid_lobanov", "F2_mid_lobanov"]
    )

    Xp = acoustic_matrix(sub[sub["phoneme_label"] == p])
    Xq = acoustic_matrix(sub[sub["phoneme_label"] == q])

    if len(Xp) < 2 or len(Xq) < 2:
        return np.nan

    cp = Xp.mean(axis=0)
    cq = Xq.mean(axis=0)

    diff = cp - cq

    if distance_type == "euclidean":
        return float(np.sqrt(np.dot(diff, diff)))

    if distance_type == "mahalanobis":
        X = np.vstack([Xp, Xq])
        cov = np.cov(X, rowvar=False) + np.eye(2) * 1e-6
        inv_cov = np.linalg.inv(cov)
        return float(np.sqrt(diff.T @ inv_cov @ diff))

    raise ValueError(distance_type)


def neural_distance_for_pair(tokens, X, p, q):
    """
    Neural cosine distance for one phoneme pair.
    """
    idx_p = tokens.index[tokens["phoneme_label"] == p].to_numpy()
    idx_q = tokens.index[tokens["phoneme_label"] == q].to_numpy()

    if len(idx_p) < 2 or len(idx_q) < 2:
        return np.nan

    cp = X[idx_p].mean(axis=0)
    cq = X[idx_q].mean(axis=0)

    return cosine_distance_between_centroids(cp, cq)


def bootstrap_pair_distances(tokens, neural, selected_pairs, n_boot, random_state):
    """
    Speaker-level bootstrap CIs for selected phoneme-pair distances.
    """
    rng = np.random.default_rng(random_state)

    speakers = tokens["speaker_id"].dropna().unique()

    rows = []

    for pair in selected_pairs:
        p, q = pair[0], pair[1]

        if p not in tokens["phoneme_label"].values or q not in tokens["phoneme_label"].values:
            continue

        distances = {
            "acoustic_euclidean": [],
            "acoustic_mahalanobis": [],
            "whisper_layer6": [],
            "whisper_layer20": [],
            "xlsr_layer3": [],
            "xlsr_layer9": [],
            "xlsr_layer18": [],
        }

        for _ in range(n_boot):
            sampled_speakers = rng.choice(speakers, size=len(speakers), replace=True)

            parts = []

            for speaker in sampled_speakers:
                parts.append(tokens[tokens["speaker_id"] == speaker])

            boot_df = pd.concat(parts, ignore_index=False)

            distances["acoustic_euclidean"].append(
                acoustic_distance_for_pair(boot_df, p, q, "euclidean")
            )
            distances["acoustic_mahalanobis"].append(
                acoustic_distance_for_pair(boot_df, p, q, "mahalanobis")
            )

            for rep_name, X_all in neural.items():
                distances[rep_name].append(
                    neural_distance_for_pair(boot_df, X_all, p, q)
                )

        for rep, values in distances.items():
            values = np.array(values, dtype=float)
            values = values[~np.isnan(values)]

            if len(values) == 0:
                continue

            rows.append({
                "phoneme_1": p,
                "phoneme_2": q,
                "representation": rep,
                "n_bootstrap_valid": len(values),
                "distance_mean": float(np.mean(values)),
                "ci_lower_2.5": float(np.quantile(values, 0.025)),
                "ci_upper_97.5": float(np.quantile(values, 0.975)),
            })

    return pd.DataFrame(rows)


def vector_for_representation(tokens, neural, representation):
    """
    Return feature matrix for classifier.
    """
    if representation == "acoustic":
        X = acoustic_matrix(tokens)
        return X

    return neural[representation]


def normalise_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = np.nan
    return X / norms


def nearest_centroid_predict(X_train, y_train, X_test, representation):
    """
    Nearest-centroid prediction.

    Acoustic uses Euclidean distance.
    Neural uses cosine similarity.
    """
    labels = sorted(pd.Series(y_train).dropna().unique())

    centroids = []
    kept_labels = []

    for label in labels:
        idx = np.where(y_train == label)[0]

        if len(idx) == 0:
            continue

        centroids.append(X_train[idx].mean(axis=0))
        kept_labels.append(label)

    centroids = np.vstack(centroids)

    if representation == "acoustic":
        distances = np.sqrt(
            ((X_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        )
        pred_idx = np.argmin(distances, axis=1)
    else:
        X_test_norm = normalise_rows(X_test)
        centroids_norm = normalise_rows(centroids)
        similarities = X_test_norm @ centroids_norm.T
        pred_idx = np.nanargmax(similarities, axis=1)

    return np.array([kept_labels[i] for i in pred_idx])


def leave_one_speaker_out_classifier(tokens, neural, phonemes):
    """
    Leave-one-speaker-out nearest centroid classification.
    """
    rows = []

    usable = tokens[tokens["phoneme_label"].isin(phonemes)].copy()
    usable = usable.dropna(subset=["speaker_id", "phoneme_label", "L1_status"])

    for representation in REPRESENTATIONS:
        X_all = vector_for_representation(tokens, neural, representation)

        for speaker in sorted(usable["speaker_id"].dropna().unique()):
            test_idx = usable.index[usable["speaker_id"] == speaker].to_numpy()
            train_idx = usable.index[usable["speaker_id"] != speaker].to_numpy()

            X_train = X_all[train_idx]
            X_test = X_all[test_idx]

            y_train = tokens.loc[train_idx, "phoneme_label"].to_numpy()
            y_test = tokens.loc[test_idx, "phoneme_label"].to_numpy()

            if representation == "acoustic":
                valid_train = ~np.isnan(X_train).any(axis=1)
                valid_test = ~np.isnan(X_test).any(axis=1)

                X_train = X_train[valid_train]
                y_train = y_train[valid_train]

                X_test = X_test[valid_test]
                y_test = y_test[valid_test]
                test_idx = test_idx[valid_test]

            if len(X_test) == 0:
                continue

            y_pred = nearest_centroid_predict(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                representation=representation,
            )

            speaker_l1_status = tokens.loc[test_idx, "L1_status"].iloc[0]

            for idx, true, pred in zip(test_idx, y_test, y_pred):
                rows.append({
                    "representation": representation,
                    "token_index": int(idx),
                    "speaker_id": tokens.loc[idx, "speaker_id"],
                    "L1_status": tokens.loc[idx, "L1_status"],
                    "gender": tokens.loc[idx, "gender"],
                    "true_phoneme": true,
                    "predicted_phoneme": pred,
                    "correct": bool(true == pred),
                })

    return pd.DataFrame(rows)


def classifier_summary(predictions):
    """
    Overall and group-level accuracy.
    """
    rows = []

    for representation, group in predictions.groupby("representation"):
        rows.append({
            "representation": representation,
            "subset": "all",
            "accuracy": accuracy_score(group["true_phoneme"], group["predicted_phoneme"]),
            "n_tokens": len(group),
        })

        for l1_status, sub in group.groupby("L1_status"):
            rows.append({
                "representation": representation,
                "subset": l1_status,
                "accuracy": accuracy_score(sub["true_phoneme"], sub["predicted_phoneme"]),
                "n_tokens": len(sub),
            })

    return pd.DataFrame(rows)


def classifier_per_class_f1(predictions):
    """
    Per-class F1 for each representation.
    """
    rows = []

    for representation, group in predictions.groupby("representation"):
        labels = sorted(group["true_phoneme"].unique())

        f1s = f1_score(
            group["true_phoneme"],
            group["predicted_phoneme"],
            labels=labels,
            average=None,
            zero_division=0,
        )

        for label, f1 in zip(labels, f1s):
            rows.append({
                "representation": representation,
                "phoneme_label": label,
                "f1_score": float(f1),
                "n_tokens": int((group["true_phoneme"] == label).sum()),
            })

    return pd.DataFrame(rows)


def plot_confusion(predictions, representation, output_path):
    """
    Confusion matrix heatmap for one representation.
    """
    sub = predictions[predictions["representation"] == representation]

    labels = sorted(sub["true_phoneme"].unique())

    cm = confusion_matrix(
        sub["true_phoneme"],
        sub["predicted_phoneme"],
        labels=labels,
        normalize="true",
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(cm, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted phoneme")
    ax.set_ylabel("True phoneme")
    ax.set_title(f"Confusion matrix: {representation}")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Row-normalised proportion")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def compute_mcnemar_tests(predictions):
    """
    McNemar tests comparing matched classifier correctness.
    """
    reps = REPRESENTATIONS

    wide = predictions.pivot_table(
        index="token_index",
        columns="representation",
        values="correct",
        aggfunc="first",
    )

    rows = []

    for i, rep_a in enumerate(reps):
        for rep_b in reps[i + 1:]:
            sub = wide[[rep_a, rep_b]].dropna()

            a_correct = sub[rep_a].astype(bool).to_numpy()
            b_correct = sub[rep_b].astype(bool).to_numpy()

            both_wrong = np.sum(~a_correct & ~b_correct)
            a_only = np.sum(a_correct & ~b_correct)
            b_only = np.sum(~a_correct & b_correct)
            both_correct = np.sum(a_correct & b_correct)

            table = [[both_wrong, b_only], [a_only, both_correct]]

            result = mcnemar(table, exact=False, correction=True)

            rows.append({
                "representation_1": rep_a,
                "representation_2": rep_b,
                "n_matched_tokens": len(sub),
                "rep1_correct_rep2_wrong": int(a_only),
                "rep1_wrong_rep2_correct": int(b_only),
                "statistic": float(result.statistic),
                "p_value": float(result.pvalue),
            })

    return pd.DataFrame(rows)


def main():
    min_tokens = int(snakemake.params.min_tokens_per_phoneme)
    n_boot = int(snakemake.params.bootstrap_iterations)
    random_state = int(snakemake.params.random_state)
    selected_pairs = list(snakemake.params.selected_pairs)

    tokens, neural = load_data()

    phonemes = valid_phonemes(tokens, min_tokens=min_tokens)

    distance_parts = [
        acoustic_distance_tables(tokens, phonemes)
    ]

    for rep_name, X in neural.items():
        distance_parts.append(
            neural_distance_table(tokens, X, rep_name, phonemes)
        )

    distances = pd.concat(distance_parts, ignore_index=True)
    mantel = compute_mantel_table(distances)

    bootstrap = bootstrap_pair_distances(
        tokens=tokens,
        neural=neural,
        selected_pairs=selected_pairs,
        n_boot=n_boot,
        random_state=random_state,
    )

    predictions = leave_one_speaker_out_classifier(
        tokens=tokens,
        neural=neural,
        phonemes=phonemes,
    )

    summary = classifier_summary(predictions)
    per_class_f1 = classifier_per_class_f1(predictions)
    mcnemar_table = compute_mcnemar_tests(predictions)

    Path(snakemake.output.distances).parent.mkdir(parents=True, exist_ok=True)
    Path(snakemake.output.confusion_acoustic).parent.mkdir(parents=True, exist_ok=True)

    distances.to_csv(snakemake.output.distances, index=False)
    mantel.to_csv(snakemake.output.mantel, index=False)
    bootstrap.to_csv(snakemake.output.bootstrap, index=False)
    summary.to_csv(snakemake.output.classifier_summary, index=False)
    per_class_f1.to_csv(snakemake.output.per_class_f1, index=False)
    predictions.to_csv(snakemake.output.predictions, index=False)
    mcnemar_table.to_csv(snakemake.output.mcnemar, index=False)

    output_map = {
        "acoustic": snakemake.output.confusion_acoustic,
        "whisper_layer6": snakemake.output.confusion_whisper_layer6,
        "whisper_layer20": snakemake.output.confusion_whisper_layer20,
        "xlsr_layer3": snakemake.output.confusion_xlsr_layer3,
        "xlsr_layer9": snakemake.output.confusion_xlsr_layer9,
        "xlsr_layer18": snakemake.output.confusion_xlsr_layer18,
    }

    for representation, output_path in output_map.items():
        plot_confusion(predictions, representation, output_path)

    print("Saved 6.2 inter-phoneme distance and classifier results.")


if __name__ == "__main__":
    main()