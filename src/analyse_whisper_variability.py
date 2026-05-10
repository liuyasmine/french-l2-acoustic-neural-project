from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MIN_TOKENS_PER_GROUP = 20


def load_representation(pca_path, tokens_path):
    """
    Load Whisper PCA-50 representations and merge them with token metadata.
    """
    data = np.load(pca_path, allow_pickle=True)

    X = data["X"]
    token_indices = data["token_indices"]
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

    return X, tokens, token_indices, layer


def compute_variability(X, tokens):
    """
    For each phoneme and L1 group:
    1. compute centroid in PCA-50 space
    2. compute each token's Euclidean distance to that centroid
    3. summarise the distances
    """
    rows = []

    tokens = tokens.copy()
    tokens["row_index"] = np.arange(len(tokens))

    group_cols = ["phoneme_label", "L1_status"]

    for (phoneme, l1_status), group in tokens.groupby(group_cols):
        if len(group) < MIN_TOKENS_PER_GROUP:
            continue

        indices = group["row_index"].to_numpy()
        vectors = X[indices]

        centroid = vectors.mean(axis=0)

        distances = np.sqrt(((vectors - centroid) ** 2).sum(axis=1))

        rows.append({
            "phoneme_label": phoneme,
            "L1_status": l1_status,
            "n_tokens": len(group),
            "mean_distance": float(distances.mean()),
            "median_distance": float(np.median(distances)),
            "sd_distance": float(distances.std()),
        })

    return pd.DataFrame(rows)


def plot_variability(table, layer, output_path):
    """
    Plot mean distance to phoneme centroid by phoneme and L1 status.
    """
    pivot = table.pivot(
        index="phoneme_label",
        columns="L1_status",
        values="mean_distance"
    )

    # Sort phonemes alphabetically for a stable plot.
    pivot = pivot.sort_index()

    ax = pivot.plot(kind="bar", figsize=(14, 6))

    ax.set_xlabel("Phoneme")
    ax.set_ylabel("Mean distance to phoneme centroid")
    ax.set_title(f"Whisper layer {layer} phoneme variability")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="L1 status")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    pca_path = Path(snakemake.input.pca_npz)
    tokens_path = Path(snakemake.input.tokens)
    table_path = Path(snakemake.output.table)
    figure_path = Path(snakemake.output.figure)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    X, tokens, token_indices, layer = load_representation(
        pca_path=pca_path,
        tokens_path=tokens_path
    )

    table = compute_variability(X, tokens)

    table.to_csv(table_path, index=False)
    plot_variability(table, layer, figure_path)

    print(f"Saved Whisper layer {layer} variability table to {table_path}")
    print(f"Saved Whisper layer {layer} variability plot to {figure_path}")

    print("\nMean variability by L1 status:")
    print(table.groupby("L1_status")["mean_distance"].mean())


if __name__ == "__main__":
    main()