from pathlib import Path
import pandas as pd
from textgrid import TextGrid


def read_metadata(metadata_path):
    metadata = pd.read_csv(metadata_path, sep=";")

    metadata["spk"] = metadata["spk"].astype(str).str.strip()

    metadata["L1_status"] = metadata["L1"].map({
        "fr": "L1",
        "ru": "L2"
    })

    metadata["gender"] = metadata["Gender"].astype(str).str.strip()

    return metadata


def get_tier(textgrid, tier_name): #words,phones
    for tier in textgrid:
        if tier.name.lower() == tier_name.lower():
            return tier

    available = [tier.name for tier in textgrid]
    raise ValueError(f"Could not find tier '{tier_name}'. Available tiers: {available}")


def get_sentence_id(words_tier):
    words = []

    for interval in words_tier:
        word = interval.mark.strip()
        if word:
            words.append(word)

    target_words = [
        w for w in words
        if w.lower() not in ["dis", "trois", "fois"]
    ]

    if target_words:
        return " ".join(target_words)

    # Fallback: if something unexpected happens, use the whole sentence
    return " ".join(words)

def find_wav_path(textgrid_path):
    wav_path = textgrid_path.with_suffix(".wav")

    if wav_path.exists():
        return str(wav_path)

    candidates = list(textgrid_path.parent.glob(textgrid_path.stem + ".*"))

    for candidate in candidates:
        if candidate.suffix.lower() == ".wav":
            return str(candidate)

    # If no wav file is found, return an empty string.
    return ""

def parse_one_textgrid(textgrid_path, speaker_id, speaker_info):
    tg = TextGrid.fromFile(str(textgrid_path))

    words_tier = get_tier(tg, "words")
    phones_tier = get_tier(tg, "phones")

    sentence_id = get_sentence_id(words_tier)
    wav_path = find_wav_path(textgrid_path)

    rows = []

    for phone_interval in phones_tier:
        phoneme = phone_interval.mark.strip()

        # Empty intervals are silence or pauses. They are not phoneme tokens, so we skip them.
        if phoneme == "":
            continue

        onset = float(phone_interval.minTime)
        offset = float(phone_interval.maxTime)
        duration_ms = (offset - onset) * 1000

        row = {
            "speaker_id": speaker_id,
            "sentence_id": sentence_id,
            "recording_id": textgrid_path.stem,
            "phoneme_label": phoneme,
            "onset": onset,
            "offset": offset,
            "duration_ms": duration_ms,
            "L1_status": speaker_info["L1_status"],
            "gender": speaker_info["gender"],
            "wav_path": wav_path,
        }

        rows.append(row)

    return rows


def main():
    raw_dir = Path(snakemake.input.raw_dir)
    metadata_path = Path(snakemake.input.metadata)
    output_path = Path(snakemake.output.tokens)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = read_metadata(metadata_path)

    metadata_by_speaker = metadata.set_index("spk").to_dict(orient="index")

    all_rows = []

    speaker_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])

    for speaker_dir in speaker_dirs:
        speaker_id = speaker_dir.name

        speaker_info = metadata_by_speaker[speaker_id]

        textgrid_files = sorted(speaker_dir.glob("*.TextGrid"))

        for textgrid_path in textgrid_files:
            rows = parse_one_textgrid(
                textgrid_path=textgrid_path,
                speaker_id=speaker_id,
                speaker_info=speaker_info
            )

            all_rows.extend(rows)

    tokens = pd.DataFrame(all_rows)

    # For each speaker and each sentence_id, the first recording is repetition 1, second is repetition 2, etc.
    if not tokens.empty:
        recording_table = (
            tokens[["speaker_id", "sentence_id", "recording_id"]]
            .drop_duplicates()
            .sort_values(["speaker_id", "sentence_id", "recording_id"])
        )

        recording_table["repetition_index"] = (
            recording_table
            .groupby(["speaker_id", "sentence_id"])
            .cumcount() + 1
        )

        tokens = tokens.merge(
            recording_table,
            on=["speaker_id", "sentence_id", "recording_id"],
            how="left"
        )

        tokens = tokens[
            [
                "speaker_id",
                "sentence_id",
                "repetition_index",
                "phoneme_label",
                "onset",
                "offset",
                "duration_ms",
                "L1_status",
                "gender",
                "recording_id",
                "wav_path"
            ]
        ]

    tokens.to_csv(output_path, index=False)

    print(f"Wrote {len(tokens)} phoneme tokens to {output_path}")

    if not tokens.empty:
        print(tokens.head())


if __name__ == "__main__":
    main()