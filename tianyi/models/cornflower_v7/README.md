# Cornflower v7 on A100

[Cornflower v7](https://huggingface.co/Toooajk/Cornflower_v7/tree/19b16123e55ddac20562e551f355a72926c189e6) is a Stable Diffusion 1.5 model for illustrations.
The first run downloads the checkpoint, six embeddings, the Phantom
hypernetwork and the [CLIP encoder](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c/text_encoder) from Hugging Face.

## Inference

The [preset](config.json) uses 20 DPM2 ancestral steps with Karras sigmas,
guidance 7 and CLIP skip 2 at 640 × 960. The initial noise uses the requested
seed. The sampler draws noise for subsequent steps from a separate CUDA
generator seeded with that value plus 31,337.

```sh
bash tianyi/models/cornflower_v7/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/cornflower_v7/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts,
one image per prompt and seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model cornflower_v7
```
