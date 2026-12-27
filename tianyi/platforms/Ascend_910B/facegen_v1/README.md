# FaceGen v1 on Ascend 910B

Generate a 128 × 128 portrait with [FaceGen v1](https://huggingface.co/LH-Tech-AI/FaceGen-v1).

```sh
bash tianyi/platforms/Ascend_910B/facegen_v1/run.sh --seed 42 --output-dir /outputs/portraits
```

[Clean-FID](../../../../evaluation/clean_fid/) compares 100 generated portraits with [96 Wikimedia Commons crops](../../../../evaluation/commons_portraits/sources.jsonl) and reports FID and KID.

```sh
python3 -m evaluation.clean_fid.evaluate_ascend910b --model facegen_v1
```
