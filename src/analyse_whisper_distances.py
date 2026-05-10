from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MIN_TOKENS_PER_PHONEME = 20


def load_representation(pca_path, tokens_path):
    """
    Load Whisper PCA-50 representations and merge them with token metadata.
    """
    data = np.load(pca_path, allow_pickle=True)

    X = data["X"]
    layer = int(data["layer"])
    pca_dim = int(data["pca_dim"])

    if pca_dim != 50:
        raise ValueError(
            f"This analysis expects PCA dimension 50, but got {pca_dim}."
        )

    tokens = pd.read_csv(tokens_path).reset_index(drop=True)

    if len(tokens) != X.shape[0]:
        raise ValueError(
            f"tokens.csv has {len(tokens)} rows, but representation matrix has {X.shape[0]} rows."
        )

    return X, tokens, layer


def compute_phoneme_centroids(X, tokens):
    """
    Compute one centroid per phoneme label.

    A centroid is the mean PCA-50 vector of all tokens of that phoneme.
    Rare phonemes are excluded.
    """
    tokens = tokens.copy()
    tokens["row_index"] = np.arange(len(tokens))

    rows = []

    for phoneme, group in tokens.groupby("phoneme_label"):
        if len(group) < MIN_TOKENS_PER_PHONEME:
            continue

        indices = group["row_index"].to_numpy()
        vectors = X[indices]

        centroid = vectors.mean(axis=0)

        row = {
            "phoneme_label": phoneme,
            "n_tokens": len(group),
        }

        for i, value in enumerate(centroid):
            row[f"dim_{i}"] = float(value)

        rows.append(row)

    centroids = pd.DataFrame(rows)

    return centroids


def compute_distance_table(centroids):
    """
    Compute pairwise Euclidean distances between phoneme centroids.
    """
    phonemes = centroids["phoneme_label"].tolist()

    dim_cols = [c for c in centroids.columns if c.startswith("dim_")]
    centroid_matrix = centroids[dim_cols].to_numpy()

    rows = []

    for i, phoneme_1 in enumerate(phonemes):
        for j, phoneme_2 in enumerate(phonemes):
            v1 = centroid_matrix[i]
            v2 = centroid_matrix[j]

            distance = np.sqrt(((v1 - v2) ** 2).sum())

            rows.append({
                "phoneme_1": phoneme_1,
                "phoneme_2": phoneme_2,
                "distance": float(distance),
            })

    return pd.DataFrame(rows)


def distance_matrix(distance_table):
    """
    Convert long-format distance table into a square matrix.
    """
    matrix = distance_table.pivot(
        index="phoneme_1",
        columns="phoneme_2",
        values="distance"
    )

    # Stable alphabetical order.
    labels = sorted(matrix.index.tolist())
    matrix = matrix.loc[labels, labels]

    return matrix


def plot_heatmap(matrix, layer, output_path):
    """
    Plot a heatmap of pairwise phoneme distances.
    """
    fig, ax = plt.subplots(figsize=(10, 9))

    im = ax.imshow(matrix.values)

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))

    ax.set_xticklabels(matrix.columns)
    ax.set_yticklabels(matrix.index)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    ax.set_title(f"Whisper layer {layer}: inter-phoneme distances")
    ax.set_xlabel("Phoneme")
    ax.set_ylabel("Phoneme")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Euclidean distance between phoneme centroids")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    pca_path = Path(snakemake.input.pca_npz)
    tokens_path = Path(snakemake.input.tokens)
    table_path = Path(snakemake.output.table)
    heatmap_path = Path(snakemake.output.heatmap)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_path.parent.mkdir(parents=True, exist_ok=True)

    X, tokens, layer = load_representation(
        pca_path=pca_path,
        tokens_path=tokens_path
    )

    centroids = compute_phoneme_centroids(X, tokens)
    distances = compute_distance_table(centroids)
    matrix = distance_matrix(distances)

    distances.insert(0, "layer", layer)

    distances.to_csv(table_path, index=False)
    plot_heatmap(matrix, layer, heatmap_path)

    print(f"Saved Whisper layer {layer} distance table to {table_path}")
    print(f"Saved Whisper layer {layer} distance heatmap to {heatmap_path}")

    print("\nLargest distances:")
    print(
        distances[distances["phoneme_1"] != distances["phoneme_2"]]
        .sort_values("distance", ascending=False)
        .head(10)
    )

    print("\nSmallest non-zero distances:")
    print(
        distances[distances["distance"] > 0]
        .sort_values("distance")
        .head(10)
    )


if __name__ == "__main__":
    main()