# Luna Diffusion on MLU590

Luna Diffusion is a Stable Diffusion fine-tune for stylized fantasy illustrations. The runner loads the merged checkpoint in FP16 using the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/proximasanfinetuning/luna-diffusion/blob/b119f82f9979a0c3a8310983c3b8991ecd184fb5/luna_diffusion_2-2.ckpt) · [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/luna_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/luna_diffusion/run.sh \
  --prompt 'an illustration of a moonlit lake and a stone bridge' --seed 42 --output /outputs/luna_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.68125**, with 77/80 and 8/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model luna_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/luna_diffusion/geneval100-mlu590/`.
