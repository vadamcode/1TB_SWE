import json
import sys
import time

from transformers import pipeline

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "sample/input.txt"
    dst = sys.argv[2] if len(sys.argv) > 2 else "sample/output.json"

    with open(src, encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    classifier = pipeline("sentiment-analysis", model=MODEL)

    start = time.time()
    predictions = classifier(texts)
    elapsed = time.time() - start

    results = []
    for text, pred in zip(texts, predictions):
        results.append({"text": text, "label": pred["label"], "score": round(pred["score"], 4)})
        print(f"{pred['label']:8} {pred['score']:.3f}  {text}")

    print(f"\n{len(texts)} texts in {elapsed:.2f}s ({elapsed / len(texts) * 1000:.0f} ms/text)")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "seconds": round(elapsed, 3), "results": results}, f, indent=2)
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()
