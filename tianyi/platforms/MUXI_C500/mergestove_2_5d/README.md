# MergeStove 2.5D on MetaX C500

[MergeStove 2.5D](https://huggingface.co/LieDeath/MergeStove2.5D/tree/d99c2c327b384ef1f3a7e28d6428a55d986d0d53)
is an anime-style Stable Diffusion checkpoint for noncommercial use.
The first run downloads the original mk1/mk2 blend and its VAE from Hugging Face.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/mergestove_2_5d/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/mergestove_2_5d/bench.png
```

The [settings](config.json) follow the [author’s two-pass recipe](https://huggingface.co/LieDeath/MergeStove2.5D/blob/fe8f90e99c4e09b39ed33d6833f836a91eae6ace/README.md).
Both passes use 15 DPM++ SDE Karras steps and guidance 8. The first pass
works at 512 × 512 resolution. The second doubles the latent dimensions
and denoises at strength 0.7 for a 1024 × 1024 result.

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mergestove_2_5d
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds
42–141. Each seed controls both the initial noise and the Brownian noise on CPU.
