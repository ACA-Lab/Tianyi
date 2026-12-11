# PixelCascade128 v0.1 on MLU590

[PixelCascade128](https://huggingface.co/nerijs/pixelcascade128-v0.1/tree/bf52ed230987437b45ba4f3da8390c091d1cf877) adapts the Stable Cascade Stage C prior and its CLIP encoder for pixel art. The launcher downloads the pinned prior, decoder and adapter. The BF16 workflow uses CPU offload and generates 512 × 512 images with 20 prior steps at guidance 4 and 10 decoder steps at guidance 0.

```sh
tianyi/platforms/MLU_590/pixelcascade128/run.sh --prompt 'pixel art, a cute corgi' --seed 42 --output /outputs/corgi.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixelcascade128
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.41250 on A100 and 0.42500 on MLU590.
