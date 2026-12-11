# Playground v2 512px Base on MLU590

Playground v2 is an SDXL text-to-image model. The launcher downloads the [pinned 512px checkpoint](https://huggingface.co/playgroundai/playground-v2-512px-base/tree/c89d27faa6c9c6cf393dbec85dd7df4a34f5399a). The archived run used 50 Euler ancestral steps, guidance 7.5 and a seeded CPU generator. The denoiser runs in FP16, and the VAE upcasts for decoding.

```sh
tianyi/platforms/MLU_590/playground_v2_512px_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model playground_v2_512px_base
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.78750 on A100 and 0.81875 on MLU590.
