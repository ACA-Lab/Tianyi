# Arc2Face identity evaluation

The 48 inputs are the frozen Frankfurt Book Fair 2025 subset of the
[Commons portrait crops](../commons_portraits/README.md). The photos supply
reference identities. Each contributes one generation at seed 42 plus its
position in the subset.

The evaluator detects the largest faces with SCRFD at 640 × 640 and threshold
0.5, aligns them using five landmarks, then compares 512-dimensional FacexLib
IR-SE50 embeddings. Missing generations or detections contribute zero to the
48-image mean. This measures identity similarity.

```bash
python3 -m evaluation.arc2face_identity.evaluate
```

The A100 archive `M000683-arc2face-commons2025-identity-20261108` scored
**0.1340987036625544**. The detector returned a face in 10 of the 48 outputs.
The evaluator writes per-image results and both aggregate means to `metrics.json`.

[FacexLib](https://github.com/xinntao/facexlib) · [Source crops and attribution](../commons_portraits/sources.jsonl)
