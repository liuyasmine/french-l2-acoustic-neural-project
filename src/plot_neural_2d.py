from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_colour_column(colour_name):
    if colour_name == "phoneme":
        return "phoneme_label"
    if colour_name == "l1":
        return "L1_status"
    if colour_name == "gender":
        return "gender"
    raise ValueError(f"Unknown colour variable: {colour_name}")


def main():
    tokens_path = Path(snakemake.input.tokens)
    embedding_path = Path(snakemake.input.embedding)
    output_path = Path(snakemake.output.figure)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = snakemake.wildcards.model
    layer = snakemake.wildcards.layer
    method = snakemake.wildcards.method
    colour_name = snakemake.wildcards.colour

    colour_col = get_colour_column(colour_name)

    tokens = pd.read_csv(tokens_path).reset_index(drop=True)
    data = np.load(embedding_path, allow_pickle=True)

    X = data["X"]

    if len(tokens) != X.shape[0]:
        raise ValueError(
            f"tokens.csv has {len(tokens)} rows but embedding has {X.shape[0]} rows."
        )

    df = tokens.copy()
    df["D1"] = X[:, 0]
    df["D2"] = X[:, 1]

    fig, ax = plt.subplots(figsize=(9, 7))

    categories = sorted(df[colour_col].dropna().unique())

    for cat in categories:
        sub = df[df[colour_col] == cat]

        ax.scatter(
            sub["D1"],
            sub["D2"],
            s=5,
            alpha=0.25,
            label=str(cat),
        )

    ax.set_title(
        f"{model.upper()} layer {layer} {method.upper()}-2 coloured by {colour_col}"
    )
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.grid(True, alpha=0.3)

    if len(categories) <= 20:
        ax.legend(markerscale=3, fontsize=8, frameon=False)
    else:
        # Too many phonemes: use no legend, otherwise the plot becomes unreadable.
        ax.text(
            0.01,
            0.99,
            f"{len(categories)} categories",
            transform=ax.transAxes,
            va="top",
            ha="left",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved neural 2D plot to {output_path}")


if __name__ == "__main__":
    main()