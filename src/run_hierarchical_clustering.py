from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


REPRESENTATIONS = [
    "acoustic",
    "whisper_layer6",
    "whisper_layer20",
    "xlsr_layer3",
    "xlsr_layer9",
    "xlsr_layer18",
]


def load_inputs():
    acoustic_norm = pd.read_csv(snakemake.input.acoustic_norm).reset_index(drop=True)
    acoustic_raw = pd.read_csv(snakemake.input.acoustic_raw).reset_index(drop=True)

    # keep raw columns, but use normalized metadata alignment
    tokens = acoustic_norm.copy()

    for col in ["duration", "SCG", "F1_mid", "F2_mid"]:
        if col in acoustic_raw.columns and col not in tokens.columns:
            tokens[col] = acoustic_raw[col]

    neural = {
        "whisper_layer6": np.load(snakemake.input.whisper_layer6, allow_pickle=True)["X"],
        "whisper_layer20": np.load(snakemake.input.whisper_layer20, allow_pickle=True)["X"],
        "xlsr_layer3": np.load(snakemake.input.xlsr_layer3, allow_pickle=True)["X"],
        "xlsr_layer9": np.load(snakemake.input.xlsr_layer9, allow_pickle=True)["X"],
        "xlsr_layer18": np.load(snakemake.input.xlsr_layer18, allow_pickle=True)["X"],
    }

    for name, X in neural.items():
        if len(tokens) != X.shape[0]:
            raise ValueError(f"{name}: token rows {len(tokens)} != X rows {X.shape[0]}")

    return tokens, neural


def phoneme_metadata():
    """
    Ground-truth broad phonological labels for French oral vowels.
    Adjust if your corpus uses different labels.
    """
    meta = {
        "i": {"front_back": "front", "height": "high", "rounding_group": "front_unrounded"},
        "e": {"front_back": "front", "height": "mid", "rounding_group": "front_unrounded"},
        "ɛ": {"front_back": "front", "height": "mid", "rounding_group": "front_unrounded"},
        "a": {"front_back": "front", "height": "low", "rounding_group": "front_unrounded"},
        "ɑ": {"front_back": "back", "height": "low", "rounding_group": "back_unrounded"},
        "u": {"front_back": "back", "height": "high", "rounding_group": "back_rounded"},
        "o": {"front_back": "back", "height": "mid", "rounding_group": "back_rounded"},
        "ɔ": {"front_back": "back", "height": "mid", "rounding_group": "back_rounded"},
        "y": {"front_back": "front", "height": "high", "rounding_group": "front_rounded"},
        "ø": {"front_back": "front", "height": "mid", "rounding_group": "front_rounded"},
        "œ": {"front_back": "front", "height": "mid", "rounding_group": "front_rounded"},
    }
    return meta


def available_phonemes(tokens, phonemes, min_tokens):
    counts = tokens["phoneme_label"].value_counts()
    return [p for p in phonemes if counts.get(p, 0) >= min_tokens]


def acoustic_vowel_centroids(tokens, vowels):
    rows = []

    for p in vowels:
        sub = tokens[tokens["phoneme_label"] == p]
        X = sub[["F1_mid_lobanov", "F2_mid_lobanov"]].dropna().to_numpy()

        if len(X) == 0:
            continue

        rows.append({
            "phoneme_label": p,
            "F1": X[:, 0].mean(),
            "F2": X[:, 1].mean(),
        })

    df = pd.DataFrame(rows)
    labels = df["phoneme_label"].tolist()
    X = df[["F1", "F2"]].to_numpy()

    return labels, X


def acoustic_cv_centroids(tokens, phonemes):
    """
    Acoustic features for vowels + consonants:
    F1/F2 lobanov, duration, SCG.
    Missing values are imputed after centroiding.
    """
    rows = []

    feature_cols = []

    for col in ["F1_mid_lobanov", "F2_mid_lobanov", "duration", "SCG"]:
        if col in tokens.columns:
            feature_cols.append(col)

    for p in phonemes:
        sub = tokens[tokens["phoneme_label"] == p]

        row = {"phoneme_label": p}

        for col in feature_cols:
            row[col] = sub[col].mean(skipna=True)

        rows.append(row)

    df = pd.DataFrame(rows)

    labels = df["phoneme_label"].tolist()
    X = df[feature_cols].to_numpy()

    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)

    return labels, X


def neural_phoneme_centroids(tokens, X_all, phonemes):
    labels = []
    centroids = []

    for p in phonemes:
        idx = tokens.index[tokens["phoneme_label"] == p].to_numpy()

        if len(idx) == 0:
            continue

        labels.append(p)
        centroids.append(X_all[idx].mean(axis=0))

    return labels, np.vstack(centroids)


def cluster_and_evaluate(labels, X, representation, task, ground_truth_dict, k_values):
    """
    Ward hierarchical clustering with Euclidean distance after scaling.

    For neural cosine-oriented embeddings, we L2-normalise the centroids before Ward.
    Ward requires Euclidean geometry, so this approximates cosine structure because
    Euclidean distance between normalised vectors is monotonic with cosine distance.
    """
    X_scaled = StandardScaler().fit_transform(X)

    if representation != "acoustic":
        norms = np.linalg.norm(X_scaled, axis=1, keepdims=True)
        norms[norms == 0] = 1
        X_scaled = X_scaled / norms

    Z = linkage(X_scaled, method="ward")

    rows = []
    assignment_rows = []

    for truth_name, k in k_values.items():
        pred = fcluster(Z, t=k, criterion="maxclust")

        truth = [ground_truth_dict[label][truth_name] for label in labels]

        ari = adjusted_rand_score(truth, pred)

        if len(set(pred)) > 1 and len(set(pred)) < len(pred):
            sil = silhouette_score(X_scaled, pred)
        else:
            sil = np.nan

        rows.append({
            "task": task,
            "representation": representation,
            "truth_partition": truth_name,
            "k": k,
            "ari": ari,
            "silhouette": sil,
            "n_items": len(labels),
        })

        for label, gt, cluster in zip(labels, truth, pred):
            assignment_rows.append({
                "task": task,
                "representation": representation,
                "truth_partition": truth_name,
                "item": label,
                "ground_truth": gt,
                "cluster": int(cluster),
            })

    return pd.DataFrame(rows), pd.DataFrame(assignment_rows), Z, X_scaled


def save_dendrogram(Z, labels, title, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    dendrogram(
        Z,
        labels=labels,
        leaf_rotation=90,
        ax=ax,
    )

    ax.set_title(title)
    ax.set_ylabel("Ward distance")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def speaker_vectors(tokens, neural, representation, vowels):
    """
    Represent each speaker by concatenated per-vowel means.
    """
    speakers = sorted(tokens["speaker_id"].dropna().unique())

    rows = []
    labels = []

    for speaker in speakers:
        speaker_parts = []

        speaker_tokens = tokens[tokens["speaker_id"] == speaker]

        if len(speaker_tokens) == 0:
            continue

        if representation == "acoustic":
            for v in vowels:
                sub = speaker_tokens[speaker_tokens["phoneme_label"] == v]
                vals = sub[["F1_mid_lobanov", "F2_mid_lobanov"]].mean(skipna=True).to_numpy()
                speaker_parts.extend(vals)
        else:
            X_all = neural[representation]

            for v in vowels:
                idx = speaker_tokens.index[speaker_tokens["phoneme_label"] == v].to_numpy()

                if len(idx) == 0:
                    vals = np.full(X_all.shape[1], np.nan)
                else:
                    vals = X_all[idx].mean(axis=0)

                speaker_parts.extend(vals)

        vector = np.array(speaker_parts, dtype=float)

        rows.append({
            "speaker_id": speaker,
            "L1_status": speaker_tokens["L1_status"].iloc[0],
            "gender": speaker_tokens["gender"].iloc[0],
        })
        labels.append(vector)

    info = pd.DataFrame(rows)
    X = np.vstack(labels)

    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)

    return info, X


def speaker_clustering(tokens, neural, vowels):
    ari_rows = []
    assignment_rows = {}
    dendrograms = {}

    for representation in REPRESENTATIONS:
        info, X = speaker_vectors(tokens, neural, representation, vowels)

        if representation != "acoustic":
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1
            X = X / norms

        Z = linkage(X, method="ward")

        for truth_name in ["L1_status", "gender"]:
            pred = fcluster(Z, t=2, criterion="maxclust")
            truth = info[truth_name].to_numpy()

            ari = adjusted_rand_score(truth, pred)

            sil = silhouette_score(X, pred)

            ari_rows.append({
                "representation": representation,
                "truth_partition": truth_name,
                "k": 2,
                "ari": ari,
                "silhouette": sil,
                "n_speakers": len(info),
            })

            for _, row in info.iterrows():
                assignment_rows.setdefault(representation, [])

            for speaker_id, gt, cluster in zip(info["speaker_id"], truth, pred):
                assignment_rows[representation].append({
                    "representation": representation,
                    "truth_partition": truth_name,
                    "speaker_id": speaker_id,
                    "ground_truth": gt,
                    "cluster": int(cluster),
                })

        dendrograms[representation] = (Z, info["speaker_id"].astype(str).tolist())

    speaker_ari = pd.DataFrame(ari_rows)
    speaker_assignments = pd.concat(
        [pd.DataFrame(v) for v in assignment_rows.values()],
        ignore_index=True,
    )

    return speaker_ari, speaker_assignments, dendrograms


def main():
    min_tokens = int(snakemake.params.min_tokens_per_phoneme)
    oral_vowels = list(snakemake.params.oral_vowels)
    consonants = list(snakemake.params.consonants)

    tokens, neural = load_inputs()

    vowel_meta = phoneme_metadata()

    vowels = available_phonemes(tokens, oral_vowels, min_tokens)
    vowels = [v for v in vowels if v in vowel_meta]

    # 9.1 vowel clustering
    vowel_ari_parts = []
    vowel_assign_parts = []
    vowel_dendrograms = {}

    for representation in REPRESENTATIONS:
        if representation == "acoustic":
            labels, X = acoustic_vowel_centroids(tokens, vowels)
        else:
            labels, X = neural_phoneme_centroids(tokens, neural[representation], vowels)

        ground = {label: vowel_meta[label] for label in labels}

        ari, assignments, Z, X_scaled = cluster_and_evaluate(
            labels=labels,
            X=X,
            representation=representation,
            task="oral_vowels",
            ground_truth_dict=ground,
            k_values={
                "front_back": 2,
                "height": 3,
            },
        )

        vowel_ari_parts.append(ari)
        vowel_assign_parts.append(assignments)
        vowel_dendrograms[representation] = (Z, labels)

    vowel_ari = pd.concat(vowel_ari_parts, ignore_index=True)
    vowel_assignments = pd.concat(vowel_assign_parts, ignore_index=True)

    # 9.2 consonant/vowel boundary
    cv_phonemes = available_phonemes(tokens, vowels + consonants, min_tokens)

    cv_ground = {}

    for p in cv_phonemes:
        if p in vowels:
            cv_ground[p] = {"cv_class": "vowel"}
        else:
            cv_ground[p] = {"cv_class": "consonant"}

    cv_ari_parts = []
    cv_assign_parts = []

    for representation in REPRESENTATIONS:
        if representation == "acoustic":
            labels, X = acoustic_cv_centroids(tokens, cv_phonemes)
        else:
            labels, X = neural_phoneme_centroids(tokens, neural[representation], cv_phonemes)

        ground = {label: cv_ground[label] for label in labels}

        ari, assignments, Z, X_scaled = cluster_and_evaluate(
            labels=labels,
            X=X,
            representation=representation,
            task="consonant_vowel_boundary",
            ground_truth_dict=ground,
            k_values={
                "cv_class": 2,
            },
        )

        cv_ari_parts.append(ari)
        cv_assign_parts.append(assignments)

    cv_ari = pd.concat(cv_ari_parts, ignore_index=True)
    cv_assignments = pd.concat(cv_assign_parts, ignore_index=True)

    # 9.3 speaker clustering
    speaker_ari, speaker_assignments, speaker_dendrograms = speaker_clustering(
        tokens=tokens,
        neural=neural,
        vowels=vowels,
    )

    # Write tables
    output_paths = [
        snakemake.output.vowels_ari,
        snakemake.output.vowel_assignments,
        snakemake.output.cv_ari,
        snakemake.output.cv_assignments,
        snakemake.output.speakers_ari,
        snakemake.output.speaker_assignments,
    ]

    for p in output_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    vowel_ari.to_csv(snakemake.output.vowels_ari, index=False)
    vowel_assignments.to_csv(snakemake.output.vowel_assignments, index=False)
    cv_ari.to_csv(snakemake.output.cv_ari, index=False)
    cv_assignments.to_csv(snakemake.output.cv_assignments, index=False)
    speaker_ari.to_csv(snakemake.output.speakers_ari, index=False)
    speaker_assignments.to_csv(snakemake.output.speaker_assignments, index=False)

    # Dendrograms
    Path(snakemake.output.vowel_acoustic).parent.mkdir(parents=True, exist_ok=True)

    vowel_output_map = {
        "acoustic": snakemake.output.vowel_acoustic,
        "whisper_layer6": snakemake.output.vowel_whisper_layer6,
        "whisper_layer20": snakemake.output.vowel_whisper_layer20,
        "xlsr_layer3": snakemake.output.vowel_xlsr_layer3,
        "xlsr_layer9": snakemake.output.vowel_xlsr_layer9,
        "xlsr_layer18": snakemake.output.vowel_xlsr_layer18,
    }

    for representation, output_path in vowel_output_map.items():
        Z, labels = vowel_dendrograms[representation]
        save_dendrogram(
            Z,
            labels,
            f"Oral vowel clustering: {representation}",
            output_path,
        )

    speaker_output_map = {
        "acoustic": snakemake.output.speaker_acoustic,
        "whisper_layer6": snakemake.output.speaker_whisper_layer6,
        "xlsr_layer18": snakemake.output.speaker_xlsr_layer18,
    }

    for representation, output_path in speaker_output_map.items():
        Z, labels = speaker_dendrograms[representation]
        save_dendrogram(
            Z,
            labels,
            f"Speaker clustering: {representation}",
            output_path,
        )

    print("Saved hierarchical clustering results.")


if __name__ == "__main__":
    main()