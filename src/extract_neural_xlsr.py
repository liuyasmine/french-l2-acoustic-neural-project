from pathlib import Path
from math import gcd

import numpy as np
import pandas as pd
import torch
import soundfile as sf
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


def choose_device():
    """
    Choose the best available device.

    If CUDA is available but the GPU architecture is too old for the installed
    PyTorch build, fall back to CPU.
    """
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability(0)
        major = capability[0]

        if major >= 7:
            return torch.device("cuda")

        return torch.device("cpu")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_audio(wav_path, sampling_rate):
    """
    Load audio as mono waveform and resample it to the expected sampling rate.
    XLS-R expects 16 kHz audio.
    """
    audio, sr = sf.read(str(wav_path), dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != sampling_rate:
        divisor = gcd(sr, sampling_rate)
        up = sampling_rate // divisor
        down = sr // divisor
        audio = resample_poly(audio, up, down).astype(np.float32)
        sr = sampling_rate

    return audio, sr


def interval_to_hidden_indices(onset, offset, n_steps, audio_duration):
    """
    Map a phoneme interval to XLS-R hidden-state time indices.

    Unlike Whisper, XLS-R hidden states correspond to the actual audio duration,
    not a fixed 30-second padded window.
    """
    step_duration = audio_duration / n_steps

    indices = []

    for t in range(n_steps):
        step_start = t * step_duration
        step_end = (t + 1) * step_duration

        overlaps = (step_start < offset) and (step_end > onset)

        if overlaps:
            indices.append(t)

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
    Run XLS-R once for one recording and return hidden states
    from the selected transformer layer.

    hidden_states[0] is the feature projection output.
    hidden_states[1] is after transformer layer 1.
    """
    inputs = feature_extractor(
        audio,
        sampling_rate=sampling_rate,
        return_tensors="pt",
        padding=True,
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        outputs = model(
            input_values,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states = outputs.hidden_states

    if layer >= len(hidden_states):
        raise ValueError(
            f"Requested layer {layer}, but model returned only "
            f"{len(hidden_states) - 1} transformer layers."
        )

    selected = hidden_states[layer]

    selected = selected.squeeze(0).detach().cpu().numpy()

    return selected


def main():
    tokens_path = Path(snakemake.input.tokens)
    output_path = Path(snakemake.output.npz)

    model_name = snakemake.params.model_name
    layer = int(snakemake.params.layer)
    sampling_rate = int(snakemake.params.sampling_rate)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokens = pd.read_csv(tokens_path).reset_index(drop=True)

    if "wav_path" not in tokens.columns:
        raise ValueError(
            "tokens.csv must contain a wav_path column. "
            "Please update parse_corpus.py and rerun parse_corpus."
        )

    tokens["token_index"] = np.arange(len(tokens))

    device = choose_device()

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name)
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
        audio_duration = len(audio) / sampling_rate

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
                audio_duration=audio_duration,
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

    print(f"Saved XLS-R layer {layer} representations to {output_path}")


if __name__ == "__main__":
    main()