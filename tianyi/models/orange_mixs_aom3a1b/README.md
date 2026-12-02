# OrangeMixs AOM3A1B

The archived A100 benchmark selected the AOM3A1B checkpoint from the OrangeMixs collection. Its 512 × 512 ComfyUI workflow applies CLIP skip 2, 28 DPM++ 2M steps with the Karras schedule, guidance scale 8 and a fixed negative prompt. [Model release](https://huggingface.co/WarriorMama777/OrangeMixs/tree/ec9df50045e9687fd7ea8116db84c4ad5c4a4358) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/orange_mixs_aom3a1b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/orange_mixs_aom3a1b/bench.png
```

Run the full 100-prompt evaluation from the repository root. The archived GenEval score was **0.575**, with 76 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model orange_mixs_aom3a1b
```
