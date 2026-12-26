# Midsommar Cartoon on MLU590

[Midsommar Cartoon](https://huggingface.co/alvdansen/midsommarcartoon/tree/ee25b0353dae9bf19f5e3e733e651e7870020386) is an SDXL LoRA for cartoon illustrations. It uses the [A100 settings](../../../models/midsommar_cartoon/config.json) with adapter scale 1, 20 Euler steps and guidance 5. The FP16 pipeline produces a 768 × 768 image on one MLU.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads SDXL 1.0 from [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and the LoRA from Hugging Face. Diffusers 0.30.3 draws noise at initialization and at each Euler step. It uses the [shared A100 tables](../chronoedit_14b/README.md#inference) for these draws.

```sh
bash tianyi/platforms/MLU_590/midsommar_cartoon/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/midsommar_cartoon/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141 and scores them on the CPU. Both platforms scored **0.8625**, with 78/80 single-object and 15/20 two-object prompts correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model midsommar_cartoon
```
