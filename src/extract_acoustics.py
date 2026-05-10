from pathlib import Path
import numpy as np
import pandas as pd
import parselmouth


VOWELS = {
    "i", "e", "ɛ", "a", "ɑ", "o", "ɔ", "u", "y", "ø", "œ",
    "ə", "ɑ̃", "ɛ̃", "ɔ̃", "œ̃", "ã", "ẽ", "õ"
}

FRICATIVES = {
    "f", "v", "s", "z", "ʃ", "ʒ"
}


def is_vowel(label):
    return label in VOWELS


def is_fricative(label):
    return label in FRICATIVES


def safe_float(value):
    # Convert Praat values to normal Python floats. Parselmouth/Praat may return NaN when extraction fails.
    # We keep NaN explicitly so that we can report missing values later.
    try:
        value = float(value)
    except Exception:
        return np.nan

    if np.isnan(value):
        return np.nan

    return value


def get_max_formant(gender, max_formant_female, max_formant_male):
    gender = str(gender).strip()

    if gender == "f":
        return max_formant_female

    if gender == "m":
        return max_formant_male

    return max_formant_female


def extract_formants(segment, duration_s, gender, params):
    max_formant = get_max_formant(
        gender=gender,
        max_formant_female=params["max_formant_female"],
        max_formant_male=params["max_formant_male"]
    )

    formant = segment.to_formant_burg(
        max_number_of_formants=params["n_formants"],
        maximum_formant=max_formant
    )

    times = {
        "mid": duration_s * 0.50,
        "25": duration_s * 0.25,
        "75": duration_s * 0.75,
    }

    values = {}

    for formant_number in [1, 2, 3]:
        values[f"F{formant_number}_mid"] = safe_float(
            formant.get_value_at_time(formant_number, times["mid"])
        )

    for point in ["25", "75"]:
        for formant_number in [1, 2, 3]:
            values[f"F{formant_number}_{point}"] = np.nan

    if duration_s * 1000 > params["long_vowel_threshold_ms"]:
        for point in ["25", "75"]:
            for formant_number in [1, 2, 3]:
                values[f"F{formant_number}_{point}"] = safe_float(
                    formant.get_value_at_time(formant_number, times[point])
                )

    return values


def extract_f0(segment, params):
    pitch = segment.to_pitch(
        pitch_floor=params["pitch_floor"],
        pitch_ceiling=params["pitch_ceiling"]
    )

    f0_values = pitch.selected_array["frequency"]

    # Praat stores unvoiced frames as 0.
    voiced = f0_values[f0_values > 0]

    if len(voiced) == 0:
        return np.nan

    return float(np.mean(voiced))


def extract_scg(segment):
    spectrum = segment.to_spectrum()

    # Parselmouth spectrum stores complex values.
    # We use absolute values as magnitudes.
    values = spectrum.values
    magnitudes = np.abs(values[0])

    freqs = np.array([
        spectrum.get_frequency_from_bin_number(i + 1)
        for i in range(len(magnitudes))
    ])

    total_energy = np.sum(magnitudes)

    if total_energy == 0:
        return np.nan

    scg = np.sum(freqs * magnitudes) / total_energy
    return float(scg)


def extract_features_for_token(row, params):
    """
    Extract acoustic features for one phoneme token.
    """
    phoneme = str(row["phoneme_label"]).strip()
    wav_path = Path(row["wav_path"])

    onset = float(row["onset"])
    offset = float(row["offset"])
    duration_s = offset - onset

    features = {
        "F1_mid": np.nan,
        "F2_mid": np.nan,
        "F3_mid": np.nan,
        "F1_25": np.nan,
        "F2_25": np.nan,
        "F3_25": np.nan,
        "F1_75": np.nan,
        "F2_75": np.nan,
        "F3_75": np.nan,
        "f0_mean": np.nan,
        "SCG": np.nan,
    }

    if not wav_path.exists():
        print(f"Warning: wav file not found: {wav_path}")
        return features

    if duration_s <= 0:
        print(f"Warning: non-positive duration for token: {row.to_dict()}")
        return features

    try:
        sound = parselmouth.Sound(str(wav_path))

        segment = sound.extract_part(
            from_time=onset,
            to_time=offset,
            preserve_times=False
        )

        if is_vowel(phoneme):
            formant_values = extract_formants(
                segment=segment,
                duration_s=duration_s,
                gender=row["gender"],
                params=params
            )
            features.update(formant_values)

        features["f0_mean"] = extract_f0(segment, params)

        if is_fricative(phoneme):
            features["SCG"] = extract_scg(segment)

    except Exception as error:
        print(f"Warning: failed to process token {row.name}: {error}")

    return features


def main():
    tokens_path = Path(snakemake.input.tokens)
    output_path = Path(snakemake.output.acoustic)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    params = {
        "max_formant_female": snakemake.params.max_formant_female,
        "max_formant_male": snakemake.params.max_formant_male,
        "n_formants": snakemake.params.n_formants,
        "long_vowel_threshold_ms": snakemake.params.long_vowel_threshold_ms,
        "pitch_floor": snakemake.params.pitch_floor,
        "pitch_ceiling": snakemake.params.pitch_ceiling,
    }

    tokens = pd.read_csv(tokens_path)

    feature_rows = []

    for index, row in tokens.iterrows():
        if index % 500 == 0:
            print(f"Processing token {index + 1} / {len(tokens)}")

        features = extract_features_for_token(row, params)
        feature_rows.append(features)

    acoustic_features = pd.DataFrame(feature_rows)

    # Combine original token information with extracted acoustic features
    output = pd.concat(
        [tokens.reset_index(drop=True), acoustic_features],
        axis=1
    )

    output.to_csv(output_path, index=False)

if __name__ == "__main__":
    main()