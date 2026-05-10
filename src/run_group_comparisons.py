from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import shapiro, levene, ttest_ind, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from scipy.spatial.distance import cosine


ORAL_VOWELS = ["i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ"]


def bh_correction(df, p_col="p_value"):
    df = df.copy()
    valid = df[p_col].notna()

    df["p_adj_bh"] = np.nan
    df["significant_bh"] = False

    if valid.sum() > 0:
        reject, p_adj, _, _ = multipletests(
            df.loc[valid, p_col],
            alpha=0.05,
            method="fdr_bh",
        )
        df.loc[valid, "p_adj_bh"] = p_adj
        df.loc[valid, "significant_bh"] = reject

    return df


def safe_shapiro(values):
    values = pd.Series(values).dropna().to_numpy()

    if len(values) < 3:
        return np.nan

    # scipy shapiro warns for very large N; sample for stability.
    if len(values) > 5000:
        rng = np.random.default_rng(42)
        values = rng.choice(values, size=5000, replace=False)

    return shapiro(values).pvalue


def acoustic_l1_l2_tests(df, min_tokens):
    rows = []

    vowels = df[df["phoneme_label"].isin(ORAL_VOWELS)].copy()

    for phoneme in sorted(vowels["phoneme_label"].dropna().unique()):
        ph = vowels[vowels["phoneme_label"] == phoneme]

        for feature in ["F1_mid_lobanov", "F2_mid_lobanov"]:
            l1 = ph[ph["L1_status"] == "L1"][feature].dropna()
            l2 = ph[ph["L1_status"] == "L2"][feature].dropna()

            if len(l1) < min_tokens or len(l2) < min_tokens:
                rows.append({
                    "phoneme_label": phoneme,
                    "feature": feature,
                    "n_L1": len(l1),
                    "n_L2": len(l2),
                    "test": "not_enough_data",
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "mean_L1": l1.mean() if len(l1) else np.nan,
                    "mean_L2": l2.mean() if len(l2) else np.nan,
                    "difference_L2_minus_L1": np.nan,
                    "shapiro_p_L1": np.nan,
                    "shapiro_p_L2": np.nan,
                    "levene_p": np.nan,
                })
                continue

            shapiro_l1 = safe_shapiro(l1)
            shapiro_l2 = safe_shapiro(l2)
            levene_p = levene(l1, l2, center="median").pvalue

            normal_ok = (shapiro_l1 > 0.05) and (shapiro_l2 > 0.05)
            variance_ok = levene_p > 0.05

            if normal_ok and variance_ok:
                stat, p = ttest_ind(l1, l2, equal_var=True)
                test_name = "two_sample_t_test"
            else:
                stat, p = mannwhitneyu(l1, l2, alternative="two-sided")
                test_name = "mann_whitney_u"

            rows.append({
                "phoneme_label": phoneme,
                "feature": feature,
                "n_L1": len(l1),
                "n_L2": len(l2),
                "mean_L1": l1.mean(),
                "mean_L2": l2.mean(),
                "median_L1": l1.median(),
                "median_L2": l2.median(),
                "difference_L2_minus_L1": l2.mean() - l1.mean(),
                "shapiro_p_L1": shapiro_l1,
                "shapiro_p_L2": shapiro_l2,
                "levene_p": levene_p,
                "normality_ok": normal_ok,
                "variance_ok": variance_ok,
                "test": test_name,
                "statistic": stat,
                "p_value": p,
            })

    result = pd.DataFrame(rows)
    return bh_correction(result)


def acoustic_gender_tests(df, min_speakers=2):
    """
    Speaker-level residual gender test after Lobanov normalisation.
    For each vowel and feature, aggregate to speaker means, then compare f vs m.

    Although the assignment says "paired test", gender is not naturally paired
    by speaker. This is therefore a speaker-level group comparison.
    """
    rows = []

    vowels = df[df["phoneme_label"].isin(ORAL_VOWELS)].copy()

    speaker_means = (
        vowels
        .groupby(["phoneme_label", "speaker_id", "gender"])
        [["F1_mid_lobanov", "F2_mid_lobanov"]]
        .mean()
        .reset_index()
    )

    for phoneme in sorted(speaker_means["phoneme_label"].dropna().unique()):
        ph = speaker_means[speaker_means["phoneme_label"] == phoneme]

        for feature in ["F1_mid_lobanov", "F2_mid_lobanov"]:
            f = ph[ph["gender"] == "f"][feature].dropna()
            m = ph[ph["gender"] == "m"][feature].dropna()

            if len(f) < min_speakers or len(m) < min_speakers:
                rows.append({
                    "phoneme_label": phoneme,
                    "feature": feature,
                    "n_f_speakers": len(f),
                    "n_m_speakers": len(m),
                    "test": "not_enough_speakers",
                    "statistic": np.nan,
                    "p_value": np.nan,
                })
                continue

            shapiro_f = safe_shapiro(f)
            shapiro_m = safe_shapiro(m)
            levene_p = levene(f, m, center="median").pvalue

            normal_ok = (shapiro_f > 0.05) and (shapiro_m > 0.05)

            if normal_ok:
                stat, p = ttest_ind(f, m, equal_var=False)
                test_name = "welch_t_test_speaker_level"
            else:
                stat, p = mannwhitneyu(f, m, alternative="two-sided")
                test_name = "mann_whitney_u_speaker_level"

            rows.append({
                "phoneme_label": phoneme,
                "feature": feature,
                "n_f_speakers": len(f),
                "n_m_speakers": len(m),
                "mean_f": f.mean(),
                "mean_m": m.mean(),
                "difference_m_minus_f": m.mean() - f.mean(),
                "shapiro_p_f": shapiro_f,
                "shapiro_p_m": shapiro_m,
                "levene_p": levene_p,
                "test": test_name,
                "statistic": stat,
                "p_value": p,
            })

    result = pd.DataFrame(rows)
    return bh_correction(result)


def centroid_cosine_distance(a, b):
    return cosine(a, b)


def permutation_centroid_test(X, labels, n_perm, random_state):
    rng = np.random.default_rng(random_state)

    labels = np.array(labels)
    l1_mask = labels == "L1"
    l2_mask = labels == "L2"

    centroid_l1 = X[l1_mask].mean(axis=0)
    centroid_l2 = X[l2_mask].mean(axis=0)

    observed = centroid_cosine_distance(centroid_l1, centroid_l2)

    null = np.empty(n_perm)

    for b in range(n_perm):
        permuted = rng.permutation(labels)
        p_l1 = permuted == "L1"
        p_l2 = permuted == "L2"

        c1 = X[p_l1].mean(axis=0)
        c2 = X[p_l2].mean(axis=0)

        null[b] = centroid_cosine_distance(c1, c2)

    p_value = (np.sum(null >= observed) + 1) / (n_perm + 1)

    return observed, p_value


def neural_l1_l2_tests(tokens, neural_files, min_tokens, n_perm, random_state):
    rows = []

    for representation_name, path in neural_files.items():
        data = np.load(path, allow_pickle=True)
        X_all = data["X"]

        if len(tokens) != X_all.shape[0]:
            raise ValueError(
                f"tokens rows {len(tokens)} != neural rows {X_all.shape[0]} for {path}"
            )

        for phoneme in sorted(tokens["phoneme_label"].dropna().unique()):
            ph_indices = tokens.index[tokens["phoneme_label"] == phoneme].to_numpy()
            ph_tokens = tokens.loc[ph_indices]

            l1_count = (ph_tokens["L1_status"] == "L1").sum()
            l2_count = (ph_tokens["L1_status"] == "L2").sum()

            if l1_count < min_tokens or l2_count < min_tokens:
                rows.append({
                    "representation": representation_name,
                    "phoneme_label": phoneme,
                    "n_L1": int(l1_count),
                    "n_L2": int(l2_count),
                    "observed_cosine_distance": np.nan,
                    "p_value": np.nan,
                    "test": "not_enough_data",
                })
                continue

            X = X_all[ph_indices]
            labels = ph_tokens["L1_status"].to_numpy()

            observed, p = permutation_centroid_test(
                X=X,
                labels=labels,
                n_perm=n_perm,
                random_state=random_state,
            )

            rows.append({
                "representation": representation_name,
                "phoneme_label": phoneme,
                "n_L1": int(l1_count),
                "n_L2": int(l2_count),
                "observed_cosine_distance": observed,
                "p_value": p,
                "test": "permutation_centroid_cosine_distance",
            })

    result = pd.DataFrame(rows)

    # BH correction within each representation.
    corrected = []
    for representation, group in result.groupby("representation"):
        corrected.append(bh_correction(group))

    return pd.concat(corrected, ignore_index=True)


def main():
    acoustic_path = Path(snakemake.input.acoustic_norm)

    acoustic_l1_l2_path = Path(snakemake.output.acoustic_l1_l2)
    gender_path = Path(snakemake.output.gender)
    neural_l1_l2_path = Path(snakemake.output.neural_l1_l2)

    for path in [acoustic_l1_l2_path, gender_path, neural_l1_l2_path]:
        path.parent.mkdir(parents=True, exist_ok=True)

    min_tokens = int(snakemake.params.min_tokens_per_group)
    n_perm = int(snakemake.params.n_permutations)
    random_state = int(snakemake.params.random_state)

    df = pd.read_csv(acoustic_path).reset_index(drop=True)

    acoustic_tests = acoustic_l1_l2_tests(df, min_tokens=min_tokens)
    gender_tests = acoustic_gender_tests(df)

    neural_files = {
        "whisper_layer6": snakemake.input.whisper_layer6,
        "whisper_layer20": snakemake.input.whisper_layer20,
        "xlsr_layer3": snakemake.input.xlsr_layer3,
        "xlsr_layer9": snakemake.input.xlsr_layer9,
        "xlsr_layer18": snakemake.input.xlsr_layer18,
    }

    neural_tests = neural_l1_l2_tests(
        tokens=df,
        neural_files=neural_files,
        min_tokens=min_tokens,
        n_perm=n_perm,
        random_state=random_state,
    )

    acoustic_tests.to_csv(acoustic_l1_l2_path, index=False)
    gender_tests.to_csv(gender_path, index=False)
    neural_tests.to_csv(neural_l1_l2_path, index=False)

    print(f"Saved acoustic L1/L2 tests to {acoustic_l1_l2_path}")
    print(f"Saved gender tests to {gender_path}")
    print(f"Saved neural L1/L2 tests to {neural_l1_l2_path}")


if __name__ == "__main__":
    main()