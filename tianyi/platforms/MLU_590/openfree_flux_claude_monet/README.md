# FLUX Claude Monet LoRA on MLU590

This FLUX.1-dev LoRA gives scenes the soft brushwork and light of Impressionist painting. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/claude-monet/blob/41ba142d73894bccfb630f863414107205ac6bf7/claude-monet.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_claude_monet/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_claude_monet/run.sh \
  --prompt 'an impressionist painting of a garden by a river' --seed 42 --output /outputs/openfree_flux_claude_monet/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.89375**, with 79/80 and 16/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_claude_monet
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_claude_monet/geneval100-mlu590/`.
