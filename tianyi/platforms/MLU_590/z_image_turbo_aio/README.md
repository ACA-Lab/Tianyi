# Z-Image Turbo AIO on MLU590

[Z-Image Turbo AIO](https://huggingface.co/SeeSee21/Z-Image-Turbo-AIO/tree/0958c582880173e0cd09004baf00387ca92667d9) bundles the denoiser, text encoder and VAE in one checkpoint. The [A100 workflow](../../../models/z_image_turbo_aio/workflow.json) starts at 768 × 768 for eight steps, scales the latent by 1.5 and refines it for nine steps at denoise 0.55. Both stages use the same seed, Res Multistep, the simple schedule and CFG 1.

## Inference

The runner downloads the checkpoint from Hugging Face. Before moving the weights to the MLU, it converts FP8 denoiser weights to BF16 and FP8 text encoder weights to FP16. The output is a 1152 × 1152 PNG.

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_aio/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_aio/sample.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_aio
```

The MLU generates 100 images with seeds 42 through 141. GenEval scores them on CPU. With TF32 disabled for matrix multiplication and enabled for convolutions, the scores were 0.95000 on MLU590 and 0.94375 on A100.
