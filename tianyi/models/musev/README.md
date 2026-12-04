# MuseV ReferenceNet

The text-to-video run used MuseV ReferenceNet with the publisher's MajicMix Real v6 FP16 base. Each clip has 12 frames at 512 × 320 and 12 fps. Generation used one A100.

```bash
bash tianyi/models/musev/run.sh --prompt "A paper boat drifting down a stream" \
    --output /outputs/musev.mp4
python3 -m evaluation.vbench_t2v.evaluate --model musev
```

The archived 15-prompt VBench run scored **0.711341** across 16 dimensions. [Author code](https://github.com/TMElyralab/MuseV/tree/43370a6215afdfcd6d6af404350c132cd3b6eef8) · [Publisher weights](https://huggingface.co/TMElyralab/MuseV/tree/740152c82f8d10409656034b8c857d34d21ab4e0)
