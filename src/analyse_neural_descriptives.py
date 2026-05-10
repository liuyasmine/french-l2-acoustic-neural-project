from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def parse_embedding_info(path):
    """
    Infer model, layer, method, and dim from filename.
    """
    name = Path(path).name

    if name.startswith("features_whisper"):
        model = "whisper"
    elif name.startswith("features_xlsr"):
        model = "xlsr"
    else:
        raise ValueError(f"Cannot infer model from filename: {name}")

    layer_part = name.split("layer")[1].split("_")[0]
    layer = int(layer_part)

    if "_pca" in name:
        method = "pca"
        dim = int(name.split("_pca")[1].split(".")[0])
    elif "_umap" in name:
        method = "umap"
        dim = 2
    else:
        method = "raw"
        dim = None

    return model, layer, method, dim


def between_class_variance_ratio(X2, labels):
    """
    Ratio of between-phoneme variance to total variance in 2D space.
    """
    valid = pd.notna(labels)
    X2 = X2[valid]
    labels = labels[valid].to_numpy()

    overall_mean = X2.mean(axis=0)

    total_ss = ((X2 - overall_mean) ** 2).sum()

    between_ss = 0.0

    for label in np.unique(labels):
        group = X2[labels == label]
        centroid = group.mean(axis=0)
        between_ss += len(group) * ((centroid - overall_mean) ** 2).sum()

    if total_ss == 0:
        return np.nan

    return float(between_ss / total_ss)


def normalise_vectors(X):
    """
    L2-normalise rows for cosine similarity.
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = np.nan
    return X / norms


def sample_within_between_cosine(X, labels, n_pairs, random_state):
    """
    Estimate average within-phoneme and between-phoneme cosine similarity
    by random pair sampling.
    """
    rng = np.random.default_rng(random_state)

    valid = pd.notna(labels)
    X = X[valid]
    labels = labels[valid].to_numpy()

    X_norm = normalise_vectors(X)

    label_to_indices = {
        label: np.where(labels == label)[0]
        for label in np.unique(labels)
    }

    eligible_within_labels = [
        label for label, idx in label_to_indices.items()
        if len(idx) >= 2
    ]

    within_sims = []

    for _ in range(n_pairs):
        label = rng.choice(eligible_within_labels)
        idx = label_to_indices[label]
        i, j = rng.choice(idx, size=2, replace=False)

        sim = np.dot(X_norm[i], X_norm[j])
        within_sims.append(sim)

    all_indices = np.arange(len(labels))
    between_sims = []

    for _ in range(n_pairs):
        while True:
            i, j = rng.choice(all_indices, size=2, replace=False)
            if labels[i] != labels[j]:
                break

        sim = np.dot(X_norm[i], X_norm[j])
        between_sims.append(sim)

    within_mean = float(np.nanmean(within_sims))
    between_mean = float(np.nanmean(between_sims))

    if abs(between_mean) < 1e-8:
        ratio = np.nan
    else:
        ratio = within_mean / between_mean

    return within_mean, between_mean, ratio


def load_npz(path):
    data = np.load(path, allow_pickle=True)
    return data["X"]


def main():
    tokens_path = Path(snakemake.input.tokens)
    output_path = Path(snakemake.output.metrics)

    random_state = int(snakemake.params.random_state)
    n_pairs = int(snakemake.params.n_pairs)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokens = pd.read_csv(tokens_path).reset_index(drop=True)
    labels = tokens["phoneme_label"]

    # 2D embeddings for variance ratio
    dr_paths = (
        list(snakemake.input.whisper_pca2)
        + list(snakemake.input.whisper_umap2)
        + list(snakemake.input.xlsr_pca2)
        + list(snakemake.input.xlsr_umap2)
    )

    # PCA-50 embeddings for cosine similarity
    pca50_paths = (
        list(snakemake.input.whisper_pca50)
        + list(snakemake.input.xlsr_pca50)
    )

    similarity_lookup = {}

    for path in pca50_paths:
        model, layer, method, dim = parse_embedding_info(path)
        X50 = load_npz(path)

        within, between, ratio = sample_within_between_cosine(
            X=X50,
            labels=labels,
            n_pairs=n_pairs,
            random_state=random_state + layer,
        )

        similarity_lookup[(model, layer)] = {
            "similarity_space": "pca50",
            "within_phoneme_cosine": within,
            "between_phoneme_cosine": between,
            "similarity_ratio": ratio,
        }

    rows = []

    for path in dr_paths:
        model, layer, method, dim = parse_embedding_info(path)
        X2 = load_npz(path)

        ratio = between_class_variance_ratio(
            X2=X2,
            labels=labels,
        )

        sim_info = similarity_lookup[(model, layer)]

        rows.append({
            "model": model,
            "layer": layer,
            "dr_method": method,
            "dr_dim": dim,
            "between_class_variance_ratio_2d": ratio,
            **sim_info,
        })

    metrics = pd.DataFrame(rows)
    metrics = metrics.sort_values(["model", "layer", "dr_method"])

    metrics.to_csv(output_path, index=False)

    print(f"Saved neural descriptive metrics to {output_path}")
    print(metrics)


if __name__ == "__main__":
    main()