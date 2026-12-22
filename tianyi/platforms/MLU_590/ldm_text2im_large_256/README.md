# CompVis LDM Text-to-Image Large 256 on MLU590

[CompVis LDM Text-to-Image Large 256](https://huggingface.co/CompVis/ldm-text2im-large-256/tree/30de525ca11a880baea4962827fb6cb0bb268955) generates 256 × 256 images from text with a BERT encoder, a latent diffusion UNet and a KL autoencoder. MLU590 and A100 share the [weights and sampling settings](../../../models/ldm_text2im_large_256/config.json). Both run the model in FP32 with [50 DDIM steps, guidance 6 and eta 0.3](https://huggingface.co/CompVis/ldm-text2im-large-256/blob/30de525ca11a880baea4962827fb6cb0bb268955/README.md).

## Inference

Run from the repository root. The first run downloads the checkpoint from Hugging Face. The seed controls both the initial noise and the noise added at each DDIM step.

```bash
bash tianyi/platforms/MLU_590/ldm_text2im_large_256/run.sh \
    --prompt 'a painting of a squirrel eating a burger' --seed 42 \
    --output /outputs/ldm_text2im_large_256/sample.png
```

## GenEval

The [GenEval script](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The run scored **0.48750** on MLU590 and **0.48750** on A100. Both scores include all 100 prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ldm_text2im_large_256
```
