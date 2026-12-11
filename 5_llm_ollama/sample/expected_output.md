# Expected output (reference)

Running `python ask_llm.py` writes the real answers to `sample/output.md`:
one section per prompt with the model's answer, response time and generation speed (tokens/s).
LLM answers are not deterministic, so wording changes between runs. A correct run shows:

1. A two-sentence definition of a recommender system.
2. A one-liner such as `s[::-1]`.
3. A Turkish translation, e.g. "Makine öğrenimi modelleri yerel olarak çalışabilir."
