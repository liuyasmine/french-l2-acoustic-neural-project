from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


VOWELS_TO_ANALYSE = [
    "i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ",
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃"
]


def prepare_data(df):
    """
    Keep vowel tokens with valid Lobanov-normalised F1 and F2.
    """
    vowels = df[df["phoneme_label"].isin(VOWELS_TO_ANALYSE)].copy()

    vowels = vowels.dropna(
        subset=["F1_mid_lobanov", "F2_mid_lobanov", "L1_status"]
    )

    return vowels


def compute_variability(vowels):
    """
    For each vowel and L1 group:
    1. compute centroid in F1/F2 space
    2. compute each token's Euclidean distance to the centroid
    3. summarise distances
    """
    rows = []

    group_cols = ["phoneme_label", "L1_status"]

    for (phoneme, l1_status), group in vowels.groupby(group_cols):
        centroid_f1 = group["F1_mid_lobanov"].mean()
        centroid_f2 = group["F2_mid_lobanov"].mean()

        distances = np.sqrt(
            (group["F1_mid_lobanov"] - centroid_f1) ** 2
            + (group["F2_mid_lobanov"] - centroid_f2) ** 2
        )

        rows.append({
            "phoneme_label": phoneme,
            "L1_status": l1_status,
            "n_tokens": len(group),
            "centroid_F1": centroid_f1,
            "centroid_F2": centroid_f2,
            "mean_distance": distances.mean(),
            "median_distance": distances.median(),
            "sd_distance": distances.std(),
        })

    return pd.DataFrame(rows)


def plot_variability(table, output_path):
    """
    Make a simple grouped bar plot:
    x-axis = vowel
    y-axis = mean distance to centroid
    bars = L1 vs L2
    """
    pivot = table.pivot(
        index="phoneme_label",
        columns="L1_status",
        values="mean_distance"
    )

    # Keep a stable vowel order, but only include vowels present in the data.
    vowel_order = [v for v in VOWELS_TO_ANALYSE if v in pivot.index]
    pivot = pivot.loc[vowel_order]

    ax = pivot.plot(kind="bar", figsize=(12, 6))

    ax.set_xlabel("Vowel")
    ax.set_ylabel("Mean distance to vowel centroid")
    ax.set_title("Acoustic vowel variability by L1 status")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="L1 status")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    input_path = Path(snakemake.input.acoustic_norm)
    table_path = Path(snakemake.output.table)
    figure_path = Path(snakemake.output.figure)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    vowels = prepare_data(df)

    print(f"Number of vowel tokens used: {len(vowels)}")
    print("Vowels included:", sorted(vowels["phoneme_label"].unique()))

    variability = compute_variability(vowels)

    variability.to_csv(table_path, index=False)
    plot_variability(variability, figure_path)

    print(f"Wrote table to {table_path}")
    print(f"Wrote figure to {figure_path}")

    print("\nVariability table preview:")
    print(variability.head(20))

    print("\nMean variability by L1 status:")
    print(
        variability.groupby("L1_status")["mean_distance"]
        .mean()
    )


if __name__ == "__main__":
    main()