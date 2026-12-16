# RouWei 0.8 Base on MLU590

[RouWei 0.8](https://huggingface.co/Minthy/RouWei-0.8/tree/95b524750edf2dcbc84967ded3d1bc99deed3b53) is an illustration checkpoint for SDXL. The [A100 workflow](../../../models/rouwei_08/workflow.json) uses Euler ancestral sampling with the normal schedule, 24 steps and CFG 6 at 1024 × 1024.

## Inference

ComfyUI downloads the FP16 checkpoint from Hugging Face on first use. Both platforms draw the initial noise on the CPU. The MLU adapter uses Philox to approximate the CUDA noise added between Euler steps.

```sh
bash tianyi/platforms/MLU_590/rouwei_08/run.sh \
    --prompt 'cherry blossoms in a garden, anime illustration' \
    --seed 42 --output /outputs/rouwei_08/garden.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU scorer counted 70/80 single-object and 15/20 two-object matches. Mean category accuracy was **0.8125** on MLU590 and **0.79375** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rouwei_08
```
