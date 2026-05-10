from pathlib import Path
import pandas as pd


FEATURE_COLUMNS = [
    "F1_mid",
    "F2_mid",
    "F3_mid",
    "F1_25",
    "F2_25",
    "F3_25",
    "F1_75",
    "F2_75",
    "F3_75",
    "f0_mean",
    "SCG",
]


def missing_rate_table(df, group_columns):
    table = (
        df.groupby(group_columns)[FEATURE_COLUMNS]
        .apply(lambda x: x.isna().mean())
        .reset_index()
    )

    return table


def main():
    input_path = Path(snakemake.input.acoustic)
    output_by_phoneme = Path(snakemake.output.by_phoneme)
    output_by_group = Path(snakemake.output.by_group)
    output_by_phoneme_group = Path(snakemake.output.by_phoneme_group)

    output_by_phoneme.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    by_phoneme = missing_rate_table(df, ["phoneme_label"])
    by_group = missing_rate_table(df, ["L1_status", "gender"])
    by_phoneme_group = missing_rate_table(df, ["phoneme_label", "L1_status", "gender"])

    by_phoneme.to_csv(output_by_phoneme, index=False)
    by_group.to_csv(output_by_group, index=False)
    by_phoneme_group.to_csv(output_by_phoneme_group, index=False)


if __name__ == "__main__":
    main()