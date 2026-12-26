# Live-Avatar on MetaX C500

[Live-Avatar](https://github.com/Alibaba-Quark/LiveAvatar) animates a portrait from a speech recording and motion instructions. The C500 adapter runs all four Euler steps on one card. It offloads the attention cache to the CPU and keeps the video decoder state across 48-frame chunks.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and place a portrait and a recording in `outputs/`. Save this example as `outputs/requests.json`.

```json
{
  "speaker": {
    "image": "/outputs/portrait.png",
    "audio": "/outputs/speech.wav",
    "prompt": "The speaker raises one hand while talking.",
    "num_clip": 100
  }
}
```

Run from the repository root. The launcher downloads [Wan2.2 S2V](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B) and the [Live-Avatar LoRA](https://huggingface.co/Quark-Vision/Live-Avatar) on first use.

```sh
tianyi/platforms/MUXI_C500/live_avatar/run.sh \
  --requests /outputs/requests.json --output-dir /outputs/live_avatar --seed 42
```

The example writes `outputs/live_avatar/speaker.mp4`. Audio length determines how many chunks to generate up to the `num_clip` limit. The sampler uses guidance 0 and a 720 × 400 area request. The source aspect ratio determines the output dimensions.

## Evaluation

```sh
python3 -m evaluation.live_avatar_syncnet.evaluate_MUXIC500
```

The [StreamEval evaluation](../../../../evaluation/live_avatar_syncnet/README.md) measures lip sync on seven short clips with matching speech. Each request starts with a fresh decoder and the seed advances by one.
