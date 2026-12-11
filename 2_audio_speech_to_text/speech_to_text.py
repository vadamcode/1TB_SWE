import sys
import time

import librosa
from transformers import pipeline

MODEL = "openai/whisper-tiny.en"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "sample/jfk.flac"
    dst = sys.argv[2] if len(sys.argv) > 2 else "sample/output.txt"

    # Whisper expects 16 kHz mono audio; librosa loads and resamples any wav/flac/mp3.
    audio, sr = librosa.load(src, sr=16000, mono=True)
    duration = len(audio) / sr

    asr = pipeline("automatic-speech-recognition", model=MODEL)

    start = time.time()
    text = asr({"raw": audio, "sampling_rate": sr})["text"].strip()
    elapsed = time.time() - start

    print(f"Transcript: {text}")
    print(f"Audio {duration:.1f}s, processed in {elapsed:.2f}s (real-time factor {elapsed / duration:.2f})")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(f"model: {MODEL}\naudio_seconds: {duration:.1f}\nprocessing_seconds: {elapsed:.2f}\n\n{text}\n")
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()
