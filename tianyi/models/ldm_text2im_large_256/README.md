# CompVis LDM Text-to-Image Large 256

[CompVis LDM Text-to-Image Large 256](https://huggingface.co/CompVis/ldm-text2im-large-256/tree/30de525ca11a880baea4962827fb6cb0bb268955) generates 256 × 256 images from text with a BERT encoder, a latent diffusion UNet and a KL autoencoder. The [CompVis example](https://huggingface.co/CompVis/ldm-text2im-large-256/blob/30de525ca11a880baea4962827fb6cb0bb268955/README.md) uses 50 DDIM steps, guidance 6 and eta 0.3. The [shared settings](config.json) use one CPU generator per image for the initial noise and all 50 DDIM steps.

## Inference

```bash
bash tianyi/models/ldm_text2im_large_256/run.sh --prompt 'a painting of a squirrel eating a burger' --seed 42 --output /outputs/ldm_text2im_large_256/sample.png
```

## GenEval

On A100, [GenEval](../../../evaluation/geneval/README.md) accepted 74/80 single-object images and 1/20 two-object images. Mean category accuracy was **0.48750**.

```bash
python3 evaluation/geneval/evaluate.py --model ldm_text2im_large_256
```
