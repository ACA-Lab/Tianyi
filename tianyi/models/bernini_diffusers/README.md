# Bernini-Diffusers

Bernini generates one 512 × 512 image from text using the author’s single-GPU route, 50 denoising steps and `vae_txt_vit_wapg` guidance. The archived run used one A100 per inference process and the original CLI prompt conditioning. The checkpoint, text encoders and VAE are downloaded from the pinned repository. [Checkpoint](https://huggingface.co/ByteDance/Bernini-Diffusers/tree/b988d6af97714041e0d21a31d4faff5ac42bac09) · [Author code](https://github.com/bytedance/Bernini/tree/e6c2cf11843470b08491745947abcba9c3c6b079)

```sh
bash tianyi/models/bernini_diffusers/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M000288-bernini-geneval100-20261108` accepted 67/80 single-object and 10/20 two-object images for a GenEval100 score of **0.66875**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model bernini_diffusers
```
