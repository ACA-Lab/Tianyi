# DreamShaper 8 (ComfyUI)

The archived A100 benchmark loaded the released DreamShaper 8 pruned checkpoint in ComfyUI. Its 512 × 768 workflow uses CLIP skip 2, 30 DPM++ 2M steps with the Karras schedule, guidance scale 7 and the fixed negative prompt in the workflow. [Model release](https://huggingface.co/Lykon/DreamShaper/tree/228d79cb20811466f5c5710aa91f05dabd0b8a14) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/dreamshaper_8_comfy/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_8_comfy/bench.png
```

Run the full 100-prompt evaluation from the repository root. The archived GenEval score was **0.84375**, with 79 of 80 single-object prompts and 14 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model dreamshaper_8_comfy
```
