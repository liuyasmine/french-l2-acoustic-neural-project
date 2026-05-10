from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


VOWELS_TO_PLOT = [
    "i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ",
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃"
]


def prepare_vowel_data(df):
    """
    Keep only vowel tokens with valid normalised F1 and F2 values.
    """
    vowels = df[df["phoneme_label"].isin(VOWELS_TO_PLOT)].copy()

    vowels = vowels.dropna(
        subset=["F1_mid_lobanov", "F2_mid_lobanov", "L1_status"]
    )

    return vowels


def plot_group_vowel_space(ax, data, group_name):
    """
    Plot average vowel positions for one group, e.g. L1 or L2.
    """
    group_data = data[data["L1_status"] == group_name]

    means = (
        group_data
        .groupby("phoneme_label")[["F1_mid_lobanov", "F2_mid_lobanov"]]
        .mean()
        .reset_index()
    )

    ax.scatter(
        means["F2_mid_lobanov"],
        means["F1_mid_lobanov"],
        alpha=0.8
    )

    for _, row in means.iterrows():
        ax.text(
            row["F2_mid_lobanov"],
            row["F1_mid_lobanov"],
            row["phoneme_label"],
            fontsize=10,
            ha="center",
            va="center"
        )

    ax.set_title(f"Vowel space: {group_name}")
    ax.set_xlabel("F2 midpoint, Lobanov-normalised")
    ax.set_ylabel("F1 midpoint, Lobanov-normalised")

    # Reverse axes to match the conventional vowel chart orientation.
    ax.invert_xaxis()
    ax.invert_yaxis()

    ax.grid(True, alpha=0.3)


def main():
    input_path = Path(snakemake.input.acoustic_norm)
    output_path = Path(snakemake.output.figure)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    vowels = prepare_vowel_data(df)

    print(f"Number of vowel tokens used for plotting: {len(vowels)}")
    print("Vowels included:")
    print(sorted(vowels["phoneme_label"].unique()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    plot_group_vowel_space(axes[0], vowels, "L1")
    plot_group_vowel_space(axes[1], vowels, "L2")

    fig.suptitle("Acoustic vowel space by L1 status", fontsize=14)
    fig.tight_layout()

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Wrote figure to {output_path}")


if __name__ == "__main__":
    main()