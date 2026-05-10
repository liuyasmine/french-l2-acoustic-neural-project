from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform


def distance_matrix(distance_table):
    """
    Convert long-format distance table into a square matrix.

    Input table:
        layer, phoneme_1, phoneme_2, distance

    Output matrix:
        rows = phonemes
        columns = phonemes
        values = distances
    """
    matrix = distance_table.pivot(
        index="phoneme_1",
        columns="phoneme_2",
        values="distance"
    )

    labels = sorted(matrix.index.tolist())
    matrix = matrix.loc[labels, labels]

    return matrix


def plot_dendrogram(matrix, layer, output_path):
    """
    Plot hierarchical clustering dendrogram from a square distance matrix.
    """
    condensed = squareform(matrix.values)

    Z = linkage(condensed, method="average")

    fig, ax = plt.subplots(figsize=(12, 6))

    dendrogram(
        Z,
        labels=matrix.index.tolist(),
        ax=ax,
        leaf_rotation=45,
    )

    ax.set_title(f"Whisper layer {layer}: hierarchical clustering of phonemes")
    ax.set_xlabel("Phoneme")
    ax.set_ylabel("Whisper distance")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    input_path = Path(snakemake.input.distance_table)
    output_path = Path(snakemake.output.dendrogram)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    distance_table = pd.read_csv(input_path)

    if "layer" in distance_table.columns:
        layer = int(distance_table["layer"].iloc[0])
    else:
        layer = "unknown"

    matrix = distance_matrix(distance_table)

    plot_dendrogram(
        matrix=matrix,
        layer=layer,
        output_path=output_path,
    )

    print(f"Saved Whisper layer {layer} dendrogram to {output_path}")


if __name__ == "__main__":
    main()