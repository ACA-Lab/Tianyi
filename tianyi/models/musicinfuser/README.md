# MusicInfuser

Example input · [music-demo.mp3](music-demo.mp3)

```sh
GPU_ID=0 tianyi/models/musicinfuser/run.sh --audio /workspace/tianyi/models/musicinfuser/music-demo.mp3 \
  --prompt 'A solo dancer performs sharp hip-hop footwork' --seed 42 \
  --output /outputs/dance.mp4
```

The sampler uses one A100, 64 steps, and guidance 6. The spatial VAE decoder
uses 4 × 2 tiles and keeps all 145 frames at 30 fps. Model weights are fetched
from the [MusicInfuser release](https://huggingface.co/susunghong/MusicInfuser)
and [Mochi 1 Preview](https://huggingface.co/genmo/mochi-1-preview).

```sh
GPU_ID=0 python3 -m evaluation.musicinfuser_fma.evaluate
```

The evaluation downloads 15 tracks from [FMA Small](https://github.com/mdeff/fma)
using the [fixture manifest](../../../evaluation/musicinfuser_fma/fixtures.json).
The archived mean zero-lag Pearson correlation between audio onset strength
and frame-difference motion was **0.011266**. This is a small-sample synchrony
proxy.
