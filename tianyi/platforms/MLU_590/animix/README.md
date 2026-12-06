# AniMix on MLU590

AniMix is an SD 1.5 checkpoint for anime screenshot-style images. Both platforms use the author's base sampler with DPM++ 2M Karras at 20 steps, CFG 7, CLIP skip 2, the OrangeMix VAE and the published negative embeddings. The benchmark renders at 576 × 768. [Model card](https://huggingface.co/OedoSoldier/animix/tree/f6ced700cf89d8f1e61906b6c10089a0985ac9c4) · [Configuration](../../../models/animix/config.json)

```sh
bash tianyi/platforms/MLU_590/animix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/animix/bench.png
```

The first 100 GenEval prompts scored 0.80625 on MLU590 and 0.78125 on A100 with the shared base configuration. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model animix
```
