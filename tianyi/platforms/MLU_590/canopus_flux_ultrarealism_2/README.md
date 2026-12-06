# Canopus FLUX UltraRealism 2.0 on MLU590

This FLUX.1-dev LoRA is trained for photorealistic portraits and scenes. The MLU recipe runs T5-XXL in FP32 and casts its embeddings back to FP16 for denoising. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-UltraRealism-2.0/blob/34a63fefe46adf114a0f18d811d75b9241da6b10/Canopus-LoRA-Flux-UltraRealism.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/canopus_flux_ultrarealism_2/sample.png`.

```sh
bash tianyi/platforms/MLU_590/canopus_flux_ultrarealism_2/run.sh \
  --prompt 'a photograph of a ceramic bowl beside a sunlit window' --seed 42 --output /outputs/canopus_flux_ultrarealism_2/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 retest with FP32 T5 scored **0.91250**, with 78/80 and 17/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model canopus_flux_ultrarealism_2
```

Images, detector results and `geneval_metrics.json` go to `outputs/canopus_flux_ultrarealism_2/geneval100-mlu590/`.
