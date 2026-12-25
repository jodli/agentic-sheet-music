# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["demucs", "torch<2.6", "torchaudio<2.6", "librosa", "soundfile", "numpy<2"]
# ///
"""Split a recording into voice, bass, drums and the rest. Runs locally.

Kept out of the project environment because it needs its own Python and PyTorch (large download on first run).

Run: uv run analysis/separate.py scores/song.mp3 build/song_map/song/stems
"""

import sys
from pathlib import Path

import librosa
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

SR = 44100


def main() -> None:
    audio, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    y, _ = librosa.load(audio, sr=SR, mono=False)
    mix = torch.tensor(y if y.ndim == 2 else [y, y], dtype=torch.float32)
    mean, std = mix.mean(), mix.mean(0).std()
    model = get_model("htdemucs").eval()
    stems = apply_model(model, ((mix - mean) / std)[None], shifts=0, overlap=0.15)[0] * std + mean
    for name, stem in zip(model.sources, stems):
        sf.write(out / f"{name}.wav", stem.numpy().T, SR)
        print(out / f"{name}.wav")


if __name__ == "__main__":
    main()
