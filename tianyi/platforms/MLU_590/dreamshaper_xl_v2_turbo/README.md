# DreamShaper XL v2 Turbo on MLU590

[DreamShaper XL v2 Turbo](https://huggingface.co/Lykon/dreamshaper-xl-v2-turbo/tree/f70ad5bce436c640d23fc02cd0a6ccc787280b6e) is a Stable Diffusion XL checkpoint. The launcher downloads its pinned Diffusers snapshot from Hugging Face and preserves the archived FP16 pipeline with FP32 VAE decoding.

## Inference

```sh
bash tianyi/platforms/MLU_590/dreamshaper_xl_v2_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The A100 and MLU590 launchers share the archived GenEval recipe of 512 × 512 output, 50 Euler steps, guidance 7.5 and CPU-seeded initial noise.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_xl_v2_turbo
```

Both platforms scored 0.77500 over the 100 archived GenEval prompts.
