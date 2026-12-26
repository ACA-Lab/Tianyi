# LongCat Video Avatar 1.5 on MetaX C500

[LongCat Video Avatar](https://github.com/meituan-longcat/LongCat-Video)
animates a portrait from speech and a text prompt. The first run downloads
the [merged BF16 checkpoint](https://huggingface.co/mlx-community/LongCat-Video-Avatar-1.5-bf16-dmd-merged)
and [audio components](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.5).
The [A100 loader](../../../models/longcat_avatar_mlx/weights.py) caches the
converted tensor layout without changing weight values.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the card's render node.

Example inputs · [portrait.jpg](../../../models/longcat_avatar_mlx/portrait.jpg) · [sample-speech.wav](../../../models/longcat_avatar_mlx/sample-speech.wav)

```sh
bash tianyi/platforms/MUXI_C500/longcat_avatar_mlx/run.sh \
  --image /workspace/tianyi/models/longcat_avatar_mlx/portrait.jpg \
  --audio /workspace/tianyi/models/longcat_avatar_mlx/sample-speech.wav \
  --prompt 'A person speaks to the camera.' \
  --seed 42 --output /outputs/longcat-avatar.mp4
```

One C500 runs each clip with CPU offload. The 480p preset uses eight
distilled steps and a guidance scale of 4.0 for both text and audio.
It produces 93 frames at 25 fps.

## Evaluation

The [LibriSpeech evaluation](../../../../evaluation/longcat_avatar_librispeech/README.md)
downloads a synthetic portrait and 15 speech clips. SyncNet compares the
mouth movement in each video with its audio.

```sh
python3 -m evaluation.longcat_avatar_librispeech.evaluate_MUXIC500
```
