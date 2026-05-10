from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


VOWELS_TO_ANALYSE = [
    "i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ",
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃"
]


MIN_TOKENS = 20


def prepare_data(df):
    """
    Keep vowel tokens with valid Lobanov-normalised F1 and F2.
    """
    vowels = df[df["phoneme_label"].isin(VOWELS_TO_ANALYSE)].copy()

    vowels = vowels.dropna(
        subset=["F1_mid_lobanov", "F2_mid_lobanov", "L1_status"]
    )

    return vowels


def compute_centroids(vowels):
    """
    Compute one centroid per vowel and L1 group.

    A centroid is the mean F1/F2 position of that vowel in that group.
    """
    centroids = (
        vowels
        .groupby(["L1_status", "phoneme_label"])
        .agg(
            n_tokens=("phoneme_label", "size"),
            centroid_F1=("F1_mid_lobanov", "mean"),
            centroid_F2=("F2_mid_lobanov", "mean"),
        )
        .reset_index()
    )

    # Remove vowel groups with too few tokens.
    centroids = centroids[centroids["n_tokens"] >= MIN_TOKENS].copy()

    return centroids


def compute_distance_table(centroids):
    """
    Compute pairwise Euclidean distances between vowel centroids,
    separately for L1 and L2.
    """
    rows = []

    for l1_status, group in centroids.groupby("L1_status"):
        group = group.sort_values("phoneme_label").reset_index(drop=True)

        for i in range(len(group)):
            for j in range(len(group)):
                vowel_1 = group.loc[i, "phoneme_label"]
                vowel_2 = group.loc[j, "phoneme_label"]

                f1_1 = group.loc[i, "centroid_F1"]
                f2_1 = group.loc[i, "centroid_F2"]
                f1_2 = group.loc[j, "centroid_F1"]
                f2_2 = group.loc[j, "centroid_F2"]

                distance = np.sqrt((f1_1 - f1_2) ** 2 + (f2_1 - f2_2) ** 2)

                rows.append({
                    "L1_status": l1_status,
                    "vowel_1": vowel_1,
                    "vowel_2": vowel_2,
                    "distance": distance,
                })

    return pd.DataFrame(rows)


def distance_matrix_for_group(distance_table, l1_status):
    """
    Convert long-format distance table into a square matrix.
    """
    sub = distance_table[distance_table["L1_status"] == l1_status]

    matrix = sub.pivot(
        index="vowel_1",
        columns="vowel_2",
        values="distance"
    )

    vowel_order = [v for v in VOWELS_TO_ANALYSE if v in matrix.index]
    matrix = matrix.loc[vowel_order, vowel_order]

    return matrix


def plot_heatmap(matrix, title, output_path):
    """
    Plot a simple heatmap using matplotlib.
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(matrix.values)

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))

    ax.set_xticklabels(matrix.columns)
    ax.set_yticklabels(matrix.index)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    ax.set_title(title)
    ax.set_xlabel("Vowel")
    ax.set_ylabel("Vowel")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Euclidean distance between vowel centroids")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    input_path = Path(snakemake.input.acoustic_norm)
    table_path = Path(snakemake.output.table)
    heatmap_L1_path = Path(snakemake.output.heatmap_L1)
    heatmap_L2_path = Path(snakemake.output.heatmap_L2)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_L1_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_L2_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    vowels = prepare_data(df)
    centroids = compute_centroids(vowels)
    distance_table = compute_distance_table(centroids)

    distance_table.to_csv(table_path, index=False)

    print(f"Wrote distance table to {table_path}")
    print("\nCentroids used:")
    print(centroids)

    for group_name, output_path in [
        ("L1", heatmap_L1_path),
        ("L2", heatmap_L2_path),
    ]:
        if group_name in distance_table["L1_status"].unique():
            matrix = distance_matrix_for_group(distance_table, group_name)
            plot_heatmap(
                matrix=matrix,
                title=f"Acoustic inter-vowel distances: {group_name}",
                output_path=output_path
            )
            print(f"Wrote heatmap to {output_path}")
        else:
            print(f"Warning: no data for group {group_name}")

    print("\nDistance table preview:")
    print(distance_table.head(20))


if __name__ == "__main__":
    main()