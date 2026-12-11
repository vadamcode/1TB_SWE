import sys
import time

import ollama


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "sample/prompts.txt"
    dst = sys.argv[2] if len(sys.argv) > 2 else "sample/output.md"
    model = sys.argv[3] if len(sys.argv) > 3 else "llama3.2:3b"

    with open(src, encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]

    lines = [f"# Ollama model: {model}\n"]
    for prompt in prompts:
        start = time.time()
        resp = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
        elapsed = time.time() - start
        answer = resp["message"]["content"].strip()
        tokens = resp.get("eval_count", 0)
        speed = tokens / (resp.get("eval_duration", 1) / 1e9) if tokens else 0
        print(f"> {prompt}\n{answer}\n[{elapsed:.1f}s, {tokens} tokens, {speed:.1f} tok/s]\n")
        lines.append(f"## Prompt\n{prompt}\n\n## Answer\n{answer}\n\n_{elapsed:.1f}s, {tokens} tokens, {speed:.1f} tokens/s_\n")

    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()
