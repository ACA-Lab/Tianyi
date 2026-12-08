# Chunyu Li's LatentSync release on MLU590

LatentSync synchronizes mouth movements in a video with a speech track.
The original Hugging Face repository moved to ByteDance. Its inference and
SyncNet checkpoints match the earlier release byte for byte, so this entry
uses the same 256-pixel fixed-mask pipeline with 20 steps and guidance 1.5.
[Earlier release](https://huggingface.co/chunyu-li/LatentSync/tree/aa3ce7aadf81dfa6ce951af5643196293044972e) · [Current checkpoint source](https://huggingface.co/ByteDance/LatentSync/tree/405eda8eab9f65c1a6e0c292a5dee5a08089e2ae)

```sh
bash tianyi/platforms/MLU_590/latentsync_chunyu_li/run.sh \
    --video /outputs/source.mp4 --audio /outputs/speech.wav \
    --seed 42 --output /outputs/synced.mp4
```

The evaluation downloads the same 100 held-out CREMA-D clips as the A100 run
and scores them with SyncNet.

```sh
python3 evaluation/cremad_syncnet/evaluate_MLU590.py --model latentsync_chunyu_li
```
