# AniMix

AniMix is an SD 1.5 checkpoint for anime screenshot-style images. The base configuration uses DPM++ 2M Karras at 20 steps, CFG 7, CLIP skip 2, the OrangeMix VAE and the published negative embeddings. The benchmark renders at 576 × 768. [Model card](https://huggingface.co/OedoSoldier/animix/tree/f6ced700cf89d8f1e61906b6c10089a0985ac9c4) · [Configuration](config.json)

## Inference

The first run downloads the checkpoint, VAE and negative embeddings from Hugging Face.

```sh
bash tianyi/models/animix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animix/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model animix
```
