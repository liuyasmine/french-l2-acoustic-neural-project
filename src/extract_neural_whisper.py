from pathlib import Path
from math import gcd

import numpy as np
import pandas as pd
import torch
import soundfile as sf
from scipy.signal import resample_poly
from transformers import WhisperFeatureExtractor, WhisperModel


def choose_device():
    """
    Choose the best available device.

    On most laptops this will be CPU or MPS on Apple Silicon.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_audio(wav_path, sampling_rate):
    """
    Load audio as mono waveform and resample it to Whisper's expected sampling rate.

    Whisper expects 16 kHz mono audio.
    This function uses soundfile + scipy instead of librosa to avoid numba issues.
    """
    audio, sr = sf.read(str(wav_path), dtype="float32")

    # If stereo or multi-channel, convert to mono by averaging channels.
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample if needed.
    if sr != sampling_rate:
        divisor = gcd(sr, sampling_rate)
        up = sampling_rate // divisor
        down = sr // divisor
        audio = resample_poly(audio, up, down).astype(np.float32)
        sr = sampling_rate

    return audio, sr


def interval_to_hidden_indices(onset, offset, n_steps, max_audio_seconds):
    """
    Map a phoneme time interval to Whisper encoder hidden-state indices.

    Whisper input is padded or truncated to max_audio_seconds, usually 30 seconds.
    The encoder hidden states form a sequence over this time axis.

    We select all hidden steps whose time interval overlaps with the phoneme interval.
    """
    step_duration = max_audio_seconds / n_steps

    indices = []

    for t in range(n_steps):
        step_start = t * step_duration
        step_end = (t + 1) * step_duration

        overlaps = (step_start < offset) and (step_end > onset)

        if overlaps:
            indices.append(t)

    # If the phoneme is very short and no step overlaps, use the nearest step.
    if len(indices) == 0:
        midpoint = onset + (offset - onset) / 2
        nearest = int(round(midpoint / step_duration))
        nearest = max(0, min(nearest, n_steps - 1))
        indices = [nearest]

    return indices


def extract_layer_hidden_states(
    audio,
    feature_extractor,
    model,
    layer,
    device,
    sampling_rate,
):
    """
    Run Whisper encoder once for one recording and return hidden states
    from the selected layer.

    layer = 6 means the output after encoder layer 6.
    """
    inputs = feature_extractor(
        audio,
        sampling_rate=sampling_rate,
        return_tensors="pt",
    )

    input_features = inputs.input_features.to(device)

    with torch.no_grad():
        encoder_outputs = model.encoder(
            input_features,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states = encoder_outputs.hidden_states

    if layer >= len(hidden_states):
        raise ValueError(
            f"Requested layer {layer}, but model returned only "
            f"{len(hidden_states) - 1} encoder layers."
        )

    # hidden_states[0] is the encoder input embedding output.
    # hidden_states[1] is after encoder layer 1, etc.
    selected = hidden_states[layer]

    # Shape: (1, time_steps, hidden_dim) -> (time_steps, hidden_dim)
    selected = selected.squeeze(0).detach().cpu().numpy()

    return selected


def main():
    tokens_path = Path(snakemake.input.tokens)
    output_path = Path(snakemake.output.npz)

    model_name = snakemake.params.model_name
    layer = int(snakemake.params.layer)
    sampling_rate = int(snakemake.params.sampling_rate)
    max_audio_seconds = float(snakemake.params.max_audio_seconds)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokens = pd.read_csv(tokens_path).reset_index(drop=True)

    if "wav_path" not in tokens.columns:
        raise ValueError(
            "tokens.csv must contain a wav_path column. "
            "Please update parse_corpus.py and rerun parse_corpus."
        )

    tokens["token_index"] = np.arange(len(tokens))

    device = choose_device()

    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
    model = WhisperModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    X = None
    token_indices = tokens["token_index"].to_numpy()

    grouped = tokens.groupby("wav_path", sort=False)

    for _, (wav_path, group) in enumerate(grouped, start=1):
        wav_path = Path(wav_path)

        if not wav_path.exists():
            print(f"Warning: wav file not found: {wav_path}")
            continue

        audio, _ = load_audio(wav_path, sampling_rate=sampling_rate)

        duration_seconds = len(audio) / sampling_rate

        if duration_seconds > max_audio_seconds:
            print(
                f"Warning: {wav_path} is {duration_seconds:.2f}s, "
                f"longer than {max_audio_seconds}s. Whisper features may be truncated."
            )

        hidden = extract_layer_hidden_states(
            audio=audio,
            feature_extractor=feature_extractor,
            model=model,
            layer=layer,
            device=device,
            sampling_rate=sampling_rate,
        )

        n_steps, hidden_dim = hidden.shape

        if X is None:
            X = np.full(
                shape=(len(tokens), hidden_dim),
                fill_value=np.nan,
                dtype=np.float32,
            )

        for _, row in group.iterrows():
            onset = float(row["onset"])
            offset = float(row["offset"])

            indices = interval_to_hidden_indices(
                onset=onset,
                offset=offset,
                n_steps=n_steps,
                max_audio_seconds=max_audio_seconds,
            )

            token_vector = hidden[indices].mean(axis=0)
            X[int(row["token_index"])] = token_vector.astype(np.float32)

    np.savez_compressed(
        output_path,
        X=X,
        token_indices=token_indices,
        layer=layer,
        model_name=model_name,
    )

    print(f"Saved Whisper layer {layer} representations to {output_path}")


if __name__ == "__main__":
    main()