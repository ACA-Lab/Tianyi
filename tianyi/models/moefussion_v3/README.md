# moeFussion v3.0.0

The archived A100 run used the v3.0.0 uncond-0-fm checkpoint with its native ComfyUI workflow. It sampled 832 × 1144 images using 30 ER-SDE steps, the simple sigma schedule, guidance scale 4 and the fixed negative prompt in the workflow. [Model release](https://huggingface.co/LoliRimuru/moeFussion/tree/dc6ff2298aeeb56ac7318eb3fde126b7e72428c8) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/moefussion_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/moefussion_v3/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses 553 prompts and seeds 42–594. The score averages accuracy across six categories.

```sh
python3 evaluation/geneval/evaluate.py --model moefussion_v3 --full
```
