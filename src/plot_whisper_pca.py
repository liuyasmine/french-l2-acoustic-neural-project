from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MIN_TOKENS_PER_PHONEME = 20


def load_pca_data(pca_path, tokens_path):
    """
    Load Whisper PCA representations and merge them with token metadata.
    """
    pca_data = np.load(pca_path, allow_pickle=True)

    X = pca_data["X"]
    token_indices = pca_data["token_indices"]
    layer = int(pca_data["layer"])
    pca_dim = int(pca_data["pca_dim"])
    explained_variance_sum = float(pca_data["explained_variance_ratio_sum"])

    if pca_dim != 2:
        raise ValueError(
            f"This plotting script expects PCA dimension 2, but got {pca_dim}."
        )

    tokens = pd.read_csv(tokens_path).reset_index(drop=True)

    if len(tokens) != X.shape[0]:
        raise ValueError(
            f"tokens.csv has {len(tokens)} rows, but PCA matrix has {X.shape[0]} rows."
        )

    df = tokens.copy()
    df["PC1"] = X[:, 0]
    df["PC2"] = X[:, 1]
    df["token_index"] = token_indices

    return df, layer, explained_variance_sum


def compute_phoneme_centroids(df):
    """
    Compute one centroid per phoneme label in PCA space.

    Very rare phonemes are excluded because their centroids are unstable.
    """
    counts = df["phoneme_label"].value_counts()
    keep_labels = counts[counts >= MIN_TOKENS_PER_PHONEME].index

    df_keep = df[df["phoneme_label"].isin(keep_labels)].copy()

    centroids = (
        df_keep
        .groupby("phoneme_label")
        .agg(
            n_tokens=("phoneme_label", "size"),
            PC1=("PC1", "mean"),
            PC2=("PC2", "mean"),
        )
        .reset_index()
    )

    return df_keep, centroids


def plot_pca(df, centroids, layer, explained_variance_sum, output_path):
    """
    Plot token-level PCA cloud and phoneme centroids.
    """
    fig, ax = plt.subplots(figsize=(9, 7))

    # Token cloud
    ax.scatter(
        df["PC1"],
        df["PC2"],
        s=6,
        alpha=0.05,
    )

    # Centroids
    ax.scatter(
        centroids["PC1"],
        centroids["PC2"],
        s=80,
        alpha=0.9,
    )

    # Labels
    for _, row in centroids.iterrows():
        ax.text(
            row["PC1"],
            row["PC2"],
            row["phoneme_label"],
            fontsize=11,
            ha="center",
            va="center",
        )

    ax.set_title(
        f"Whisper layer {layer} PCA-2 by phoneme\n"
        f"Explained variance: {explained_variance_sum:.3f}"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    pca_path = Path(snakemake.input.pca_npz)
    tokens_path = Path(snakemake.input.tokens)
    output_path = Path(snakemake.output.figure)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df, layer, explained_variance_sum = load_pca_data(
        pca_path=pca_path,
        tokens_path=tokens_path,
    )

    df_keep, centroids = compute_phoneme_centroids(df)

    plot_pca(
        df=df_keep,
        centroids=centroids,
        layer=layer,
        explained_variance_sum=explained_variance_sum,
        output_path=output_path,
    )

    print(f"Saved Whisper PCA plot to {output_path}")


if __name__ == "__main__":
    main()