# HighRiseMixV2

[HighRiseMixV2](https://huggingface.co/0RisingStar0/HighRiseMixV2) is a Stable Diffusion 1.5 text-to-image checkpoint.
The A100 pipeline runs in FP16 at 512 × 768 with DPM++ 2M Karras, 25 steps and guidance 9.
A CPU generator supplies the initial noise. The checkpoint and CLIP revisions are pinned in [config.json](config.json).

## Inference

From the repository root, run the following command to download the weights and generate one image.

```bash
bash tianyi/models/highrise_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/highrise_mix/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate.py --model highrise_mix
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141.
The A100 scored **0.75000** with 76/80 single-object and 11/20 two-object prompts correct.
The images and category scores are saved in `outputs/highrise_mix/geneval100/`.
