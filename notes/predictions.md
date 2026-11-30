# Predictions

## Reproduction Check (2026-11-29)
**Test:** Run the authors' eval questions on their released finetuned model
(Mount Vesuvius, repeated negations) and on the base Qwen3.5-35B-A3B.

**Prediction:** The finetuned model will show a high belief rate, close to the
paper's reported number. The base model will show a low belief rate.

**Why:** It's the authors' own model, data and questions, so if my setup is
correct the numbers should match.

**What would change my plan:** If belief is far from their number, I'll debug
my eval setup (judge, sampling settings, scoring) before any training.

**Result:** (fill in after)
**Why my prediction was right/wrong:** (fill in after)