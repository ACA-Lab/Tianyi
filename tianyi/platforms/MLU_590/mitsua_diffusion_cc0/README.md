# Mitsua Diffusion CC0 on MLU590

[Mitsua Diffusion CC0](https://huggingface.co/Mitsua/mitsua-diffusion-cc0/tree/e917bbb7437001a1d7c21a910877c1c7c15a6aaf) is a text-to-image checkpoint from Mitsua. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/mitsua_diffusion_cc0/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/mitsua_diffusion_cc0/run.sh \
    --prompt 'a wooden bench in a park' --seed 42 --output /outputs/mitsua_diffusion_cc0/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 57 of 80 single-object images and 2 of 20 two-object images passed. The mean category accuracy was **0.40625** on MLU590 and **0.40625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mitsua_diffusion_cc0
```
