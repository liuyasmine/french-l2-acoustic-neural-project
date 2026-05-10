from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def stratified_sample(tokens, max_tokens_per_phoneme, random_state):
    """
    Sample up to max_tokens_per_phoneme tokens per phoneme.
    This keeps the RSM computation manageable and avoids domination by frequent phonemes.
    """
    sampled = (
        tokens
        .dropna(subset=["phoneme_label"])
        .groupby("phoneme_label", group_keys=False)
        .apply(
            lambda g: g.sample(
                n=min(len(g), max_tokens_per_phoneme),
                random_state=random_state
            )
        )
        .sort_index()
    )

    return sampled.index.to_numpy()


def acoustic_similarity_vector(acoustic_df, indices):
    """
    Compute upper-triangle acoustic similarity vector.

    Acoustic representation = [F1_mid_lobanov, F2_mid_lobanov]
    Similarity = negative Euclidean distance.
    """
    sub = acoustic_df.iloc[indices].copy()

    X = sub[["F1_mid_lobanov", "F2_mid_lobanov"]].to_numpy()

    valid = ~np.isnan(X).any(axis=1)
    X = X[valid]

    distances = pdist(X, metric="euclidean")
    similarities = -distances

    return similarities, valid


def neural_similarity_vector(npz_path, indices, valid_mask):
    """
    Compute upper-triangle cosine similarity vector for neural representations.

    The same sampled indices and acoustic valid mask are used so all RSMs compare
    exactly the same set of tokens.
    """
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"][indices]
    X = X[valid_mask]

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = np.nan
    X_norm = X / norms

    cosine_distances = pdist(X_norm, metric="cosine")
    cosine_similarities = 1 - cosine_distances

    return cosine_similarities


def mantel_spearman(x, y, n_permutations, random_state):
    """
    Mantel-style rank correlation between two upper-triangle vectors.
    Uses Spearman correlation and a permutation test.
    """
    rng = np.random.default_rng(random_state)

    observed_r, _ = spearmanr(x, y)

    permuted_rs = []

    for _ in range(n_permutations):
        y_perm = rng.permutation(y)
        r_perm, _ = spearmanr(x, y_perm)
        permuted_rs.append(r_perm)

    permuted_rs = np.array(permuted_rs)

    p_value = (np.sum(np.abs(permuted_rs) >= abs(observed_r)) + 1) / (
        n_permutations + 1
    )

    return float(observed_r), float(p_value)


def main():
    acoustic_path = Path(snakemake.input.acoustic_norm)
    output_path = Path(snakemake.output.table)

    max_tokens_per_phoneme = int(snakemake.params.max_tokens_per_phoneme)
    random_state = int(snakemake.params.random_state)
    n_permutations = int(snakemake.params.n_permutations)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    acoustic_df = pd.read_csv(acoustic_path).reset_index(drop=True)

    sampled_indices = stratified_sample(
        tokens=acoustic_df,
        max_tokens_per_phoneme=max_tokens_per_phoneme,
        random_state=random_state
    )

    acoustic_vec, valid_mask = acoustic_similarity_vector(
        acoustic_df=acoustic_df,
        indices=sampled_indices
    )

    neural_inputs = {
        "whisper_layer6": snakemake.input.whisper_layer6,
        "whisper_layer20": snakemake.input.whisper_layer20,
        "xlsr_layer3": snakemake.input.xlsr_layer3,
        "xlsr_layer9": snakemake.input.xlsr_layer9,
        "xlsr_layer18": snakemake.input.xlsr_layer18,
    }

    rows = []

    for name, path in neural_inputs.items():
        neural_vec = neural_similarity_vector(
            npz_path=path,
            indices=sampled_indices,
            valid_mask=valid_mask
        )

        r, p = mantel_spearman(
            x=acoustic_vec,
            y=neural_vec,
            n_permutations=n_permutations,
            random_state=random_state
        )

        rows.append({
            "comparison": f"acoustic_vs_{name}",
            "representation_1": "acoustic_F1F2",
            "representation_2": name,
            "mantel_spearman_r": r,
            "p_value": p,
            "n_tokens": int(valid_mask.sum()),
            "n_pairs": int(len(acoustic_vec)),
            "max_tokens_per_phoneme": max_tokens_per_phoneme,
            "n_permutations": n_permutations,
        })

    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)

    print(result)
    print(f"Saved RSM Mantel correlations to {output_path}")


if __name__ == "__main__":
    main()