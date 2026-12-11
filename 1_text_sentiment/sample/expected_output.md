# Expected output (reference)

Running `python sentiment.py` writes the real result to `sample/output.json`
(label + confidence score for every line of `input.txt`).

Expected labels for the sample input:

| Text | Expected label |
|---|---|
| I absolutely loved this movie, the acting was brilliant! | POSITIVE |
| The delivery was late and the package arrived damaged. | NEGATIVE |
| The product works as described, nothing special. | either (model has no NEUTRAL class, low confidence) |
| Customer support solved my problem in five minutes, great service. | POSITIVE |
| This is the worst app I have ever installed. | NEGATIVE |

The third line is included on purpose: SST-2 is a binary model, so neutral text is a known limitation.
