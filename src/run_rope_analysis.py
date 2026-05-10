from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ORAL_VOWELS = ["i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ"]


def classify_rope(ci_lower, ci_upper, rope_lower, rope_upper):
    """
    Classify a contrast relative to the ROPE.

    Equivalent:
        full CI inside ROPE

    Non-equivalent:
        full CI outside ROPE

    Indeterminate:
        CI overlaps ROPE boundary
    """
    if pd.isna(ci_lower) or pd.isna(ci_upper):
        return "not_available"

    if ci_lower >= rope_lower and ci_upper <= rope_upper:
        return "equivalent"

    if ci_lower > rope_upper or ci_upper < rope_lower:
        return "non_equivalent"

    return "indeterminate"


def bootstrap_acoustic_contrast(df, phoneme, feature, n_boot, random_state):
    """
    Speaker-level bootstrap for L2 - L1 acoustic contrast in raw Hz.

    Each bootstrap sample resamples speakers with replacement.
    """
    rng = np.random.default_rng(random_state)

    sub = df[
        (df["phoneme_label"] == phoneme)
        & df[feature].notna()
        & df["speaker_id"].notna()
        & df["L1_status"].isin(["L1", "L2"])
    ].copy()

    speakers = sub["speaker_id"].dropna().unique()

    if len(speakers) < 2:
        return np.nan, np.nan, np.nan

    l1 = sub[sub["L1_status"] == "L1"][feature].dropna()
    l2 = sub[sub["L1_status"] == "L2"][feature].dropna()

    if len(l1) == 0 or len(l2) == 0:
        return np.nan, np.nan, np.nan

    estimate = float(l2.mean() - l1.mean())

    boot_values = []

    for _ in range(n_boot):
        sampled_speakers = rng.choice(speakers, size=len(speakers), replace=True)

        parts = []

        for speaker in sampled_speakers:
            parts.append(sub[sub["speaker_id"] == speaker])

        boot = pd.concat(parts, ignore_index=False)

        boot_l1 = boot[boot["L1_status"] == "L1"][feature].dropna()
        boot_l2 = boot[boot["L1_status"] == "L2"][feature].dropna()

        if len(boot_l1) == 0 or len(boot_l2) == 0:
            continue

        boot_values.append(float(boot_l2.mean() - boot_l1.mean()))

    if len(boot_values) == 0:
        return estimate, np.nan, np.nan

    ci_lower = float(np.quantile(boot_values, 0.025))
    ci_upper = float(np.quantile(boot_values, 0.975))

    return estimate, ci_lower, ci_upper


def acoustic_rope_analysis(
    df,
    acoustic_tests,
    n_boot,
    random_state,
    rope_hz,
    min_tokens_per_group,
):
    """
    Compute acoustic L1/L2 raw-Hz contrasts and ROPE classification.
    """
    rows = []

    for phoneme in ORAL_VOWELS:
        ph = df[df["phoneme_label"] == phoneme]

        for feature in ["F1_mid", "F2_mid"]:
            if feature not in df.columns:
                raise ValueError(
                    f"{feature} not found in acoustic file. "
                    "ROPE acoustic analysis needs raw Hz F1_mid and F2_mid."
                )

            l1_n = ph[(ph["L1_status"] == "L1") & ph[feature].notna()].shape[0]
            l2_n = ph[(ph["L1_status"] == "L2") & ph[feature].notna()].shape[0]

            if l1_n < min_tokens_per_group or l2_n < min_tokens_per_group:
                rows.append({
                    "phoneme_label": phoneme,
                    "feature": feature,
                    "n_L1": l1_n,
                    "n_L2": l2_n,
                    "estimate_L2_minus_L1": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "rope_lower": -rope_hz,
                    "rope_upper": rope_hz,
                    "rope_classification": "not_enough_data",
                    "significant_bh": np.nan,
                    "p_adj_bh": np.nan,
                })
                continue

            estimate, ci_lower, ci_upper = bootstrap_acoustic_contrast(
                df=df,
                phoneme=phoneme,
                feature=feature,
                n_boot=n_boot,
                random_state=random_state + hash((phoneme, feature)) % 10000,
            )

            rope_class = classify_rope(
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                rope_lower=-rope_hz,
                rope_upper=rope_hz,
            )

            # Attach previous significance result from acoustic_l1_l2_tests.
            # That table used Lobanov feature names.
            if feature == "F1_mid":
                test_feature = "F1_mid_lobanov"
            else:
                test_feature = "F2_mid_lobanov"

            test_row = acoustic_tests[
                (acoustic_tests["phoneme_label"] == phoneme)
                & (acoustic_tests["feature"] == test_feature)
            ]

            if len(test_row):
                significant_bh = bool(test_row["significant_bh"].iloc[0])
                p_adj_bh = float(test_row["p_adj_bh"].iloc[0])
            else:
                significant_bh = np.nan
                p_adj_bh = np.nan

            rows.append({
                "phoneme_label": phoneme,
                "feature": feature,
                "n_L1": l1_n,
                "n_L2": l2_n,
                "estimate_L2_minus_L1": estimate,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "rope_lower": -rope_hz,
                "rope_upper": rope_hz,
                "rope_classification": rope_class,
                "significant_bh": significant_bh,
                "p_adj_bh": p_adj_bh,
            })

    return pd.DataFrame(rows)


def cosine_distance(a, b):
    """
    Cosine distance = 1 - cosine similarity.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return np.nan

    return float(1 - np.dot(a, b) / (norm_a * norm_b))


def centroid_distance_for_group(X, labels):
    """
    Cosine distance between L1 and L2 centroids.
    """
    labels = np.array(labels)

    l1_mask = labels == "L1"
    l2_mask = labels == "L2"

    if l1_mask.sum() == 0 or l2_mask.sum() == 0:
        return np.nan

    c1 = X[l1_mask].mean(axis=0)
    c2 = X[l2_mask].mean(axis=0)

    return cosine_distance(c1, c2)


def mean_intra_speaker_distance(tokens, X, phoneme):
    """
    Neural ROPE upper bound δ0:
    mean intra-speaker same-phoneme cosine distance.

    For each speaker with at least two tokens of this phoneme, sample all pairwise
    distances among that speaker's tokens and average.
    """
    sub = tokens[
        (tokens["phoneme_label"] == phoneme)
        & tokens["speaker_id"].notna()
    ]

    distances = []

    for _, group in sub.groupby("speaker_id"):
        idx = group.index.to_numpy()

        if len(idx) < 2:
            continue

        vectors = X[idx]

        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                d = cosine_distance(vectors[i], vectors[j])
                if not np.isnan(d):
                    distances.append(d)

    if len(distances) == 0:
        return np.nan

    return float(np.mean(distances))


def bootstrap_neural_contrast(tokens, X, phoneme, n_boot, random_state):
    """
    Speaker-level bootstrap CI for L1/L2 neural centroid cosine distance.
    """
    rng = np.random.default_rng(random_state)

    sub = tokens[
        (tokens["phoneme_label"] == phoneme)
        & tokens["speaker_id"].notna()
        & tokens["L1_status"].isin(["L1", "L2"])
    ].copy()

    speakers = sub["speaker_id"].dropna().unique()

    if len(speakers) < 2:
        return np.nan, np.nan, np.nan

    idx = sub.index.to_numpy()
    estimate = centroid_distance_for_group(
        X=X[idx],
        labels=sub["L1_status"].to_numpy(),
    )

    boot_values = []

    for _ in range(n_boot):
        sampled_speakers = rng.choice(speakers, size=len(speakers), replace=True)

        parts = []

        for speaker in sampled_speakers:
            parts.append(sub[sub["speaker_id"] == speaker])

        boot = pd.concat(parts, ignore_index=False)

        boot_idx = boot.index.to_numpy()

        d = centroid_distance_for_group(
            X=X[boot_idx],
            labels=boot["L1_status"].to_numpy(),
        )

        if not np.isnan(d):
            boot_values.append(d)

    if len(boot_values) == 0:
        return estimate, np.nan, np.nan

    ci_lower = float(np.quantile(boot_values, 0.025))
    ci_upper = float(np.quantile(boot_values, 0.975))

    return estimate, ci_lower, ci_upper


def neural_rope_analysis(
    tokens,
    neural_files,
    neural_tests,
    n_boot,
    random_state,
    min_tokens_per_group,
):
    """
    Compute neural centroid-distance CIs and ROPE classifications.
    """
    rows = []

    for representation, path in neural_files.items():
        data = np.load(path, allow_pickle=True)
        X = data["X"]

        if len(tokens) != X.shape[0]:
            raise ValueError(
                f"{representation}: tokens rows = {len(tokens)}, X rows = {X.shape[0]}"
            )

        for phoneme in ORAL_VOWELS:
            sub = tokens[tokens["phoneme_label"] == phoneme]

            n_l1 = sub[sub["L1_status"] == "L1"].shape[0]
            n_l2 = sub[sub["L1_status"] == "L2"].shape[0]

            if n_l1 < min_tokens_per_group or n_l2 < min_tokens_per_group:
                rows.append({
                    "representation": representation,
                    "phoneme_label": phoneme,
                    "n_L1": n_l1,
                    "n_L2": n_l2,
                    "estimate_cosine_distance": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "rope_lower": 0.0,
                    "rope_upper": np.nan,
                    "rope_classification": "not_enough_data",
                    "significant_bh": np.nan,
                    "p_adj_bh": np.nan,
                })
                continue

            rope_upper = mean_intra_speaker_distance(
                tokens=tokens,
                X=X,
                phoneme=phoneme,
            )

            estimate, ci_lower, ci_upper = bootstrap_neural_contrast(
                tokens=tokens,
                X=X,
                phoneme=phoneme,
                n_boot=n_boot,
                random_state=random_state + hash((representation, phoneme)) % 10000,
            )

            rope_class = classify_rope(
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                rope_lower=0.0,
                rope_upper=rope_upper,
            )

            test_row = neural_tests[
                (neural_tests["representation"] == representation)
                & (neural_tests["phoneme_label"] == phoneme)
            ]

            if len(test_row):
                significant_bh = bool(test_row["significant_bh"].iloc[0])
                p_adj_bh = float(test_row["p_adj_bh"].iloc[0])
            else:
                significant_bh = np.nan
                p_adj_bh = np.nan

            rows.append({
                "representation": representation,
                "phoneme_label": phoneme,
                "n_L1": n_l1,
                "n_L2": n_l2,
                "estimate_cosine_distance": estimate,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "rope_lower": 0.0,
                "rope_upper": rope_upper,
                "rope_classification": rope_class,
                "significant_bh": significant_bh,
                "p_adj_bh": p_adj_bh,
            })

    return pd.DataFrame(rows)


def summary_table(acoustic, neural):
    """
    Summarise ROPE classifications.
    """
    rows = []

    acoustic = acoustic.copy()
    acoustic["representation"] = "acoustic_" + acoustic["feature"]

    acoustic_small = acoustic.rename(
        columns={
            "estimate_L2_minus_L1": "estimate",
        }
    )[["representation", "phoneme_label", "rope_classification", "estimate"]]

    neural_small = neural.rename(
        columns={
            "estimate_cosine_distance": "estimate",
        }
    )[["representation", "phoneme_label", "rope_classification", "estimate"]]

    combined = pd.concat([acoustic_small, neural_small], ignore_index=True)

    for representation, group in combined.groupby("representation"):
        total = len(group)
        counts = group["rope_classification"].value_counts()

        n_equivalent = int(counts.get("equivalent", 0))
        n_non_equivalent = int(counts.get("non_equivalent", 0))
        n_indeterminate = int(counts.get("indeterminate", 0))
        n_not_available = int(counts.get("not_enough_data", 0) + counts.get("not_available", 0))

        valid_total = total - n_not_available

        if valid_total > 0:
            prop_non_equivalent = n_non_equivalent / valid_total
        else:
            prop_non_equivalent = np.nan

        rows.append({
            "representation": representation,
            "n_total": total,
            "n_valid": valid_total,
            "n_equivalent": n_equivalent,
            "n_non_equivalent": n_non_equivalent,
            "n_indeterminate": n_indeterminate,
            "n_not_available": n_not_available,
            "proportion_non_equivalent": prop_non_equivalent,
        })

    return pd.DataFrame(rows)


def forest_plot_acoustic(df, feature, output_path, rope_hz):
    """
    Forest plot for acoustic F1/F2 L1/L2 raw-Hz contrasts.
    """
    sub = df[
        (df["feature"] == feature)
        & (df["rope_classification"] != "not_enough_data")
    ].copy()

    sub = sub.sort_values("estimate_L2_minus_L1")

    y = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(8, max(4, len(sub) * 0.45)))

    estimates = sub["estimate_L2_minus_L1"].to_numpy()
    lower = sub["ci_lower"].to_numpy()
    upper = sub["ci_upper"].to_numpy()

    xerr = np.vstack([estimates - lower, upper - estimates])

    ax.errorbar(
        estimates,
        y,
        xerr=xerr,
        fmt="o",
        capsize=3,
    )

    ax.axvspan(-rope_hz, rope_hz, alpha=0.15)
    ax.axvline(0, linestyle="--", linewidth=1)

    ax.set_yticks(y)
    ax.set_yticklabels(sub["phoneme_label"])
    ax.set_xlabel(f"L2 - L1 contrast in {feature} raw Hz")
    ax.set_ylabel("Phoneme")
    ax.set_title(f"Acoustic ROPE forest plot: {feature}")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def forest_plot_neural(df, output_path):
    """
    Forest plot for neural L1/L2 centroid cosine distances.
    To keep it readable, plot one panel-like grouped figure by representation.
    """
    reps = sorted(df["representation"].unique())

    fig, axes = plt.subplots(
        len(reps),
        1,
        figsize=(9, max(4, len(reps) * 3)),
        sharex=False,
    )

    if len(reps) == 1:
        axes = [axes]

    for ax, rep in zip(axes, reps):
        sub = df[
            (df["representation"] == rep)
            & (df["rope_classification"] != "not_enough_data")
        ].copy()

        sub = sub.sort_values("estimate_cosine_distance")

        y = np.arange(len(sub))

        estimates = sub["estimate_cosine_distance"].to_numpy()
        lower = sub["ci_lower"].to_numpy()
        upper = sub["ci_upper"].to_numpy()

        xerr = np.vstack([estimates - lower, upper - estimates])

        ax.errorbar(
            estimates,
            y,
            xerr=xerr,
            fmt="o",
            capsize=3,
        )

        rope_upper_mean = sub["rope_upper"].mean()

        ax.axvspan(0, rope_upper_mean, alpha=0.15)
        ax.axvline(rope_upper_mean, linestyle="--", linewidth=1)

        ax.set_yticks(y)
        ax.set_yticklabels(sub["phoneme_label"])
        ax.set_title(rep)
        ax.set_xlabel("L1/L2 centroid cosine distance")

    fig.suptitle("Neural ROPE forest plots", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    acoustic_raw_path = Path(snakemake.input.acoustic_raw)
    acoustic_tests_path = Path(snakemake.input.acoustic_l1_l2)
    neural_tests_path = Path(snakemake.input.neural_l1_l2)

    output_acoustic = Path(snakemake.output.acoustic)
    output_neural = Path(snakemake.output.neural)
    output_summary = Path(snakemake.output.summary)

    output_f1 = Path(snakemake.output.forest_f1)
    output_f2 = Path(snakemake.output.forest_f2)
    output_neural_plot = Path(snakemake.output.forest_neural)

    for path in [
        output_acoustic,
        output_neural,
        output_summary,
        output_f1,
        output_f2,
        output_neural_plot,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)

    n_boot = int(snakemake.params.bootstrap_iterations)
    random_state = int(snakemake.params.random_state)
    rope_hz = float(snakemake.params.acoustic_rope_hz)
    min_tokens = int(snakemake.params.min_tokens_per_group)

    acoustic_df = pd.read_csv(acoustic_raw_path).reset_index(drop=True)
    acoustic_tests = pd.read_csv(acoustic_tests_path)
    neural_tests = pd.read_csv(neural_tests_path)

    neural_files = {
        "whisper_layer6": snakemake.input.whisper_layer6,
        "whisper_layer20": snakemake.input.whisper_layer20,
        "xlsr_layer3": snakemake.input.xlsr_layer3,
        "xlsr_layer9": snakemake.input.xlsr_layer9,
        "xlsr_layer18": snakemake.input.xlsr_layer18,
    }

    acoustic_rope = acoustic_rope_analysis(
        df=acoustic_df,
        acoustic_tests=acoustic_tests,
        n_boot=n_boot,
        random_state=random_state,
        rope_hz=rope_hz,
        min_tokens_per_group=min_tokens,
    )

    neural_rope = neural_rope_analysis(
        tokens=acoustic_df,
        neural_files=neural_files,
        neural_tests=neural_tests,
        n_boot=n_boot,
        random_state=random_state,
        min_tokens_per_group=min_tokens,
    )

    summary = summary_table(
        acoustic=acoustic_rope,
        neural=neural_rope,
    )

    acoustic_rope.to_csv(output_acoustic, index=False)
    neural_rope.to_csv(output_neural, index=False)
    summary.to_csv(output_summary, index=False)

    forest_plot_acoustic(
        df=acoustic_rope,
        feature="F1_mid",
        output_path=output_f1,
        rope_hz=rope_hz,
    )

    forest_plot_acoustic(
        df=acoustic_rope,
        feature="F2_mid",
        output_path=output_f2,
        rope_hz=rope_hz,
    )

    forest_plot_neural(
        df=neural_rope,
        output_path=output_neural_plot,
    )

    print(f"Saved acoustic ROPE contrasts to {output_acoustic}")
    print(f"Saved neural ROPE contrasts to {output_neural}")
    print(f"Saved ROPE summary to {output_summary}")


if __name__ == "__main__":
    main()