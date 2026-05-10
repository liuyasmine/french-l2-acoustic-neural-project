from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform


VOWELS_TO_ANALYSE = [
    "i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ",
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃"
]


def distance_matrix_for_group(distance_table, l1_status):
    """
    Convert the long-format distance table into a square distance matrix.

    Input table format:
        L1_status, vowel_1, vowel_2, distance

    Output:
        a square matrix with vowels as rows and columns.
    """
    sub = distance_table[distance_table["L1_status"] == l1_status].copy()

    matrix = sub.pivot(
        index="vowel_1",
        columns="vowel_2",
        values="distance"
    )

    vowel_order = [v for v in VOWELS_TO_ANALYSE if v in matrix.index]
    matrix = matrix.loc[vowel_order, vowel_order]

    return matrix


def plot_dendrogram(matrix, title, output_path):
    """
    Plot a hierarchical clustering dendrogram from a square distance matrix.
    """
    # squareform converts a square distance matrix into condensed distance form,
    # which scipy linkage needs.
    condensed_distances = squareform(matrix.values)

    # average linkage is a common, stable choice for hierarchical clustering.
    Z = linkage(condensed_distances, method="average")

    fig, ax = plt.subplots(figsize=(9, 6))

    dendrogram(
        Z,
        labels=matrix.index.tolist(),
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Vowel")
    ax.set_ylabel("Acoustic distance")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    input_path = Path(snakemake.input.distance_table)
    output_L1 = Path(snakemake.output.dendrogram_L1)
    output_L2 = Path(snakemake.output.dendrogram_L2)

    output_L1.parent.mkdir(parents=True, exist_ok=True)
    output_L2.parent.mkdir(parents=True, exist_ok=True)

    distance_table = pd.read_csv(input_path)

    for group_name, output_path in [
        ("L1", output_L1),
        ("L2", output_L2),
    ]:
        if group_name not in distance_table["L1_status"].unique():
            continue

        matrix = distance_matrix_for_group(distance_table, group_name)

        plot_dendrogram(
            matrix=matrix,
            title=f"Acoustic hierarchical clustering of vowels: {group_name}",
            output_path=output_path
        )


if __name__ == "__main__":
    main()