# BrickGPT on StableText2Brick

The evaluation takes the first 25 captions from the frozen 250-caption sample of the public test split. It records whether each structure fits the build area, has no collisions or floating bricks, and passes the author's connectivity check. The archived connectivity and structure-validity rates were both **1.0**. Connectivity is a proxy for stability.

```sh
bash scripts/run_a100.sh a100-cu124-brickgpt python -m evaluation.stable_text2brick.evaluate
```
