# Redshift Diffusion 768 on MLU590

This Stable Diffusion 2 fine-tune is trained for 3D-rendered illustrations. The archived GenEval run used 512 × 512 images. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 DDIM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/redshift-diffusion-768/tree/30b5fd6173c924f9d63a205efd505843938d672d)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/redshift_diffusion_768/sample.png`.

```sh
bash tianyi/platforms/MLU_590/redshift_diffusion_768/run.sh \
  --prompt 'a clay model of a space observatory, redshift style' --seed 42 --output /outputs/redshift_diffusion_768/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.51250**, with 70/80 and 3/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model redshift_diffusion_768
```

Images, detector results and `geneval_metrics.json` go to `outputs/redshift_diffusion_768/geneval100-mlu590/`.
