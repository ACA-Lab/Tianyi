# moeFussion v3.0.0

The archived A100 run used the v3.0.0 uncond-0-fm checkpoint with its native ComfyUI workflow. It sampled 832 × 1144 images using 30 ER-SDE steps, the simple sigma schedule, guidance scale 4 and the fixed negative prompt in the workflow. [Model release](https://huggingface.co/LoliRimuru/moeFussion/tree/dc6ff2298aeeb56ac7318eb3fde126b7e72428c8) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/moefussion_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/moefussion_v3/bench.png
```

Run the full 100-prompt evaluation from the repository root. The archived GenEval score was **0.8875**, with 78 of 80 single-object prompts and 16 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model moefussion_v3
```
