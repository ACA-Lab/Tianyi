# Foto Assisted Diffusion v0 on MLU590

Foto Assisted Diffusion is an SD 1.5 model trained on HDR photos. The author
recommends 768 × 768 and also publishes a 512 × 512 version. The A100 and MLU590
runs use the latter resolution for GenEval.

## Inference

The first run downloads the [merged checkpoint](https://huggingface.co/Dunkindont/Foto-Assisted-Diffusion-FAD_V0/blob/5755e84f7c840f353e573d6bb3bcfd0d90edffee/FAD-foto-assisted-diffusion_V0.safetensors)
and the [SD 1.5 configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>).
The CPU draws the initial noise from the seed. The MLU runs CLIP, UNet and VAE
in FP16 with 50 DDIM steps, guidance 7.5 and an empty negative prompt.

```bash
bash tianyi/platforms/MLU_590/foto_assisted_diffusion_v0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/foto_assisted_diffusion_v0.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts with seeds 42–141. The MLU detector scores 80 single-object
and 20 two-object images. The final score is the mean of the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model foto_assisted_diffusion_v0
```

Read the scores in `outputs/foto_assisted_diffusion_v0/geneval100-mlu590/geneval_metrics.json`.
