# NoobAI XL V-Pred 1.0 on MLU590

[NoobAI XL V-Pred](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/tree/66aa55e3469c27c29a89813cd35dd95fb7485fa1) is an SDXL model for illustrations. It uses Euler sampling with velocity prediction and zero terminal SNR. The first run downloads the model components from Hugging Face.

## Inference

The pipeline runs in FP16. The default canvas is 832 × 1216. The sampler uses 28 steps and guidance 5.

```sh
bash tianyi/platforms/MLU_590/noobai_xl_vpred_1_0/run.sh --prompt 'a red bicycle under a tree' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt with CPU seeds 42–594. The score averages the six category accuracies over all 553 prompts.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model noobai_xl_vpred_1_0 --full
```
