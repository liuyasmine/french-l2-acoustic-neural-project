from pathlib import Path
import numpy as np
import pandas as pd


FORMANT_COLUMNS = [
    "F1_mid", "F2_mid", "F3_mid",
    "F1_25", "F2_25", "F3_25",
    "F1_75", "F2_75", "F3_75",
]


def lobanov_normalise_by_speaker(df, columns):
    """
    Apply Lobanov normalisation to formant columns.

    For each speaker and each formant column:
        normalised value = (value - speaker mean) / speaker standard deviation

    Missing values remain missing.
    """
    out = df.copy()

    for col in columns:
        if col not in out.columns:
            print(f"Warning: column {col} not found, skipping.")
            continue

        norm_col = f"{col}_lobanov"

        speaker_mean = out.groupby("speaker_id")[col].transform("mean")
        speaker_sd = out.groupby("speaker_id")[col].transform("std")

        # Avoid division by zero.
        # If a speaker has sd = 0, the normalised value is undefined.
        speaker_sd = speaker_sd.replace(0, np.nan)

        out[norm_col] = (out[col] - speaker_mean) / speaker_sd

    return out


def main():
    input_path = Path(snakemake.input.acoustic)
    output_path = Path(snakemake.output.acoustic_norm)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    norm = lobanov_normalise_by_speaker(df, FORMANT_COLUMNS)

    norm.to_csv(output_path, index=False)

if __name__ == "__main__":
    main()