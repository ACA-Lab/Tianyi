# Bernini-Diffusers

Bernini generates images from text. The C500 entry uses the author’s
single-card pipeline with the same 512 × 512 resolution, 50 UniPC steps,
seed and `vae_txt_vit_wapg` guidance as A100. It downloads the checkpoint,
text encoders and VAE on first use.
[Weights](https://huggingface.co/ByteDance/Bernini-Diffusers/tree/b988d6af97714041e0d21a31d4faff5ac42bac09) · [Author code](https://github.com/bytedance/Bernini/tree/e6c2cf11843470b08491745947abcba9c3c6b079)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/bernini_diffusers/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bernini/bench.png
```

GenEval scores 100 prompts on CPU. The archived scores were **0.68125** on C500
and **0.66875** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bernini_diffusers
```
