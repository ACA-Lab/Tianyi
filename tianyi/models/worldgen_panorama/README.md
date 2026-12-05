# WorldGen panorama

Generate a 512 × 512 panorama on one A100 with the WorldGen text-to-scene adapter on FLUX.1-dev. The launcher fetches the base and adapter, appends the author's `WorldGen` trigger, and runs the archived 20-step configuration. This entry point covers the panorama stage of WorldGen. [Upstream project](https://github.com/ZiYang-xie/WorldGen) · [Adapter](https://huggingface.co/LeoXie/WorldGen/tree/2e2b2cb4dc3144a65481f0ca26b892584436868c)

```sh
bash tianyi/models/worldgen_panorama/run.sh \
  --prompt 'A small, rustic cabin sits alone in a peaceful, snow-covered forest' \
  --seed 44 --output /outputs/panorama.png
```

[GPT-Eval3D prompt diagnostic](../../../evaluation/worldgen_gpteval3d/)
