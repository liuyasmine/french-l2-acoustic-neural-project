from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


ORAL_VOWELS = [
    "i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ"
]

SELECTED_VOWELS_FOR_REPETITIONS = [
    "i", "a", "u", "y", "ø"
]

GROUP_ORDER = [
    ("L1", "f"),
    ("L1", "m"),
    ("L2", "f"),
    ("L2", "m"),
]


def prepare_vowels(df):
    """
    Keep French oral vowels with valid Lobanov-normalised F1/F2.
    """
    vowels = df[df["phoneme_label"].isin(ORAL_VOWELS)].copy()

    vowels = vowels.dropna(
        subset=[
            "F1_mid_lobanov",
            "F2_mid_lobanov",
            "L1_status",
            "gender",
            "speaker_id",
        ]
    )

    vowels["speaker_group"] = vowels["L1_status"] + "/" + vowels["gender"]

    return vowels


def safe_cv(mean, sd):
    """
    Compute coefficient of variation as sd / abs(mean).

    Since Lobanov-normalised values can be close to zero or negative,
    return NaN when the mean is too close to zero.
    """
    if pd.isna(mean) or pd.isna(sd):
        return np.nan

    if abs(mean) < 1e-6:
        return np.nan

    return sd / abs(mean)


def iqr(series):
    """
    Interquartile range = Q3 - Q1.
    """
    q75 = series.quantile(0.75)
    q25 = series.quantile(0.25)
    return q75 - q25


def compute_descriptive_stats(vowels):
    """
    Compute mean, median, sd, IQR, and CV for F1/F2
    by phoneme and speaker group.
    """
    rows = []

    group_cols = ["phoneme_label", "L1_status", "gender"]

    for (phoneme, l1_status, gender), group in vowels.groupby(group_cols):
        f1 = group["F1_mid_lobanov"]
        f2 = group["F2_mid_lobanov"]

        f1_mean = f1.mean()
        f1_sd = f1.std()

        f2_mean = f2.mean()
        f2_sd = f2.std()

        rows.append({
            "phoneme_label": phoneme,
            "L1_status": l1_status,
            "gender": gender,
            "speaker_group": f"{l1_status}/{gender}",
            "n_tokens": len(group),
            "n_speakers": group["speaker_id"].nunique(),

            "F1_mean": f1_mean,
            "F1_median": f1.median(),
            "F1_sd": f1_sd,
            "F1_iqr": iqr(f1),
            "F1_cv": safe_cv(f1_mean, f1_sd),

            "F2_mean": f2_mean,
            "F2_median": f2.median(),
            "F2_sd": f2_sd,
            "F2_iqr": iqr(f2),
            "F2_cv": safe_cv(f2_mean, f2_sd),
        })

    stats = pd.DataFrame(rows)

    stats = stats.sort_values(
        ["phoneme_label", "L1_status", "gender"]
    ).reset_index(drop=True)

    return stats


def compute_f1_variance_decomposition(vowels):
    """
    Descriptive variance decomposition for F1 by phoneme.

    total variance:
        variance of all token-level F1 values

    inter-speaker variance:
        variance of speaker means

    intra-speaker variance:
        variance of speaker × repetition means around speaker means

    residual variance:
        variance of token-level values around speaker × repetition means

    This is a descriptive decomposition, not a formal mixed-effects model.
    """
    rows = []

    for phoneme, group in vowels.groupby("phoneme_label"):
        group = group.dropna(subset=["F1_mid_lobanov"]).copy()

        if len(group) < 2:
            continue

        total_variance = group["F1_mid_lobanov"].var()

        speaker_means = (
            group.groupby("speaker_id")["F1_mid_lobanov"]
            .mean()
        )

        inter_speaker_variance = speaker_means.var()

        rep_means = (
            group.groupby(["speaker_id", "repetition_index"])["F1_mid_lobanov"]
            .mean()
            .reset_index()
        )

        rep_means = rep_means.merge(
            speaker_means.rename("speaker_mean"),
            on="speaker_id",
            how="left"
        )

        rep_means["intra_deviation"] = (
            rep_means["F1_mid_lobanov"] - rep_means["speaker_mean"]
        )

        intra_speaker_variance = rep_means["intra_deviation"].var()

        token_means = group.merge(
            rep_means[
                ["speaker_id", "repetition_index", "F1_mid_lobanov"]
            ].rename(columns={"F1_mid_lobanov": "speaker_rep_mean"}),
            on=["speaker_id", "repetition_index"],
            how="left"
        )

        token_means["residual"] = (
            token_means["F1_mid_lobanov"]
            - token_means["speaker_rep_mean"]
        )

        residual_variance = token_means["residual"].var()

        denominator = (
            inter_speaker_variance
            + intra_speaker_variance
            + residual_variance
        )

        if denominator == 0 or pd.isna(denominator):
            inter_prop = np.nan
            intra_prop = np.nan
            residual_prop = np.nan
        else:
            inter_prop = inter_speaker_variance / denominator
            intra_prop = intra_speaker_variance / denominator
            residual_prop = residual_variance / denominator

        rows.append({
            "phoneme_label": phoneme,
            "n_tokens": len(group),
            "n_speakers": group["speaker_id"].nunique(),
            "total_variance": total_variance,
            "inter_speaker_variance": inter_speaker_variance,
            "intra_speaker_variance": intra_speaker_variance,
            "residual_variance": residual_variance,
            "inter_speaker_proportion": inter_prop,
            "intra_speaker_proportion": intra_prop,
            "residual_proportion": residual_prop,
        })

    return pd.DataFrame(rows)


def add_confidence_ellipse(ax, x, y):
    """
    Add an approximate 95% confidence ellipse for a 2D distribution.

    The ellipse is based on the covariance matrix.
    For 2D normal data, sqrt(5.991) corresponds approximately to 95%.
    """
    if len(x) < 3:
        return

    cov = np.cov(x, y)

    if np.any(np.isnan(cov)):
        return

    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    angle = np.degrees(
        np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    )

    scale = np.sqrt(5.991)

    width = 2 * scale * np.sqrt(eigenvalues[0])
    height = 2 * scale * np.sqrt(eigenvalues[1])

    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=angle,
        fill=False,
        linewidth=1,
        alpha=0.5,
    )

    ax.add_patch(ellipse)


def plot_vowel_chart_ellipses(vowels, output_path):
    """
    Vowel chart with per-phoneme centroids and 95% confidence ellipses
    for each speaker group.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)

    axes = axes.flatten()

    for ax, (l1_status, gender) in zip(axes, GROUP_ORDER):
        group_data = vowels[
            (vowels["L1_status"] == l1_status)
            & (vowels["gender"] == gender)
        ]

        for phoneme, ph_group in group_data.groupby("phoneme_label"):
            x = ph_group["F2_mid_lobanov"].to_numpy()
            y = ph_group["F1_mid_lobanov"].to_numpy()

            if len(ph_group) < 5:
                continue

            centroid_x = np.mean(x)
            centroid_y = np.mean(y)

            ax.scatter(centroid_x, centroid_y, s=40, alpha=0.9)
            ax.text(
                centroid_x,
                centroid_y,
                phoneme,
                fontsize=10,
                ha="center",
                va="center",
            )

            add_confidence_ellipse(ax, x, y)

        ax.set_title(f"{l1_status}/{gender}")
        ax.set_xlabel("F2 midpoint, Lobanov-normalised")
        ax.set_ylabel("F1 midpoint, Lobanov-normalised")
        ax.grid(True, alpha=0.3)

        # IPA-style vowel chart orientation.
        ax.invert_xaxis()
        ax.invert_yaxis()

    fig.suptitle(
        "Acoustic vowel chart with 95% confidence ellipses",
        fontsize=14
    )
    fig.tight_layout()

    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_boxplot(vowels, feature, output_path):
    """
    Box plots of F1 or F2 per phoneme, stratified by speaker group.
    """
    groups = [
        f"{l1}/{gender}" for l1, gender in GROUP_ORDER
    ]

    phonemes = [
        v for v in ORAL_VOWELS
        if v in vowels["phoneme_label"].unique()
    ]

    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(13, 12),
        sharex=True,
        sharey=True
    )

    for ax, group_name in zip(axes, groups):
        sub = vowels[vowels["speaker_group"] == group_name]

        data = [
            sub[sub["phoneme_label"] == phoneme][feature].dropna().to_numpy()
            for phoneme in phonemes
        ]

        ax.boxplot(
            data,
            labels=phonemes,
            showfliers=False
        )

        ax.set_title(group_name)
        ax.set_ylabel(feature)
        ax.grid(axis="y", alpha=0.3)

    axes[-1].set_xlabel("Phoneme")

    fig.suptitle(f"{feature} by phoneme and speaker group", fontsize=14)
    fig.tight_layout()

    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_intraspeaker_variability(vowels, output_path):
    """
    Strip-style plot of intra-speaker variability across repetitions.

    For selected vowels:
    - compute F1 standard deviation across repetitions for each speaker
    - plot each speaker-level value as a point
    """
    sub = vowels[
        vowels["phoneme_label"].isin(SELECTED_VOWELS_FOR_REPETITIONS)
    ].copy()

    rep_means = (
        sub.groupby(
            ["speaker_id", "L1_status", "gender", "phoneme_label", "repetition_index"]
        )["F1_mid_lobanov"]
        .mean()
        .reset_index()
    )

    speaker_var = (
        rep_means.groupby(
            ["speaker_id", "L1_status", "gender", "phoneme_label"]
        )["F1_mid_lobanov"]
        .std()
        .reset_index()
        .rename(columns={"F1_mid_lobanov": "intra_speaker_sd_F1"})
    )

    speaker_var = speaker_var.dropna(subset=["intra_speaker_sd_F1"])
    speaker_var["speaker_group"] = (
        speaker_var["L1_status"] + "/" + speaker_var["gender"]
    )

    phonemes = SELECTED_VOWELS_FOR_REPETITIONS
    groups = [f"{l1}/{gender}" for l1, gender in GROUP_ORDER]

    fig, axes = plt.subplots(1, len(phonemes), figsize=(15, 5), sharey=True)

    for ax, phoneme in zip(axes, phonemes):
        ph_data = speaker_var[speaker_var["phoneme_label"] == phoneme]

        positions = np.arange(len(groups))

        for pos, group_name in zip(positions, groups):
            values = ph_data[
                ph_data["speaker_group"] == group_name
            ]["intra_speaker_sd_F1"].to_numpy()

            if len(values) == 0:
                continue

            jitter = np.random.normal(loc=0, scale=0.04, size=len(values))

            ax.scatter(
                np.full(len(values), pos) + jitter,
                values,
                alpha=0.7,
                s=25,
            )

        ax.set_title(phoneme)
        ax.set_xticks(positions)
        ax.set_xticklabels(groups, rotation=45)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Within-speaker SD of F1 across repetitions")

    fig.suptitle(
        "Intra-speaker variability across repetitions",
        fontsize=14
    )
    fig.tight_layout()

    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    input_path = Path(snakemake.input.acoustic_norm)

    stats_path = Path(snakemake.output.stats)
    variance_path = Path(snakemake.output.variance)
    vowel_chart_path = Path(snakemake.output.vowel_chart)
    boxplot_f1_path = Path(snakemake.output.boxplot_f1)
    boxplot_f2_path = Path(snakemake.output.boxplot_f2)
    intra_plot_path = Path(snakemake.output.intra_plot)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    variance_path.parent.mkdir(parents=True, exist_ok=True)
    vowel_chart_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    vowels = prepare_vowels(df)

    stats = compute_descriptive_stats(vowels)
    variance = compute_f1_variance_decomposition(vowels)

    stats.to_csv(stats_path, index=False)
    variance.to_csv(variance_path, index=False)

    plot_vowel_chart_ellipses(vowels, vowel_chart_path)
    plot_boxplot(vowels, "F1_mid_lobanov", boxplot_f1_path)
    plot_boxplot(vowels, "F2_mid_lobanov", boxplot_f2_path)
    plot_intraspeaker_variability(vowels, intra_plot_path)

    print(f"Saved descriptive statistics to {stats_path}")
    print(f"Saved F1 variance decomposition to {variance_path}")
    print(f"Saved figures to {vowel_chart_path.parent}")


if __name__ == "__main__":
    main()