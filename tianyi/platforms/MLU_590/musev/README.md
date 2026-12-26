# MuseV ReferenceNet on MLU590

[MuseV](https://github.com/TMElyralab/MuseV) generates a reference frame from the prompt with MajicMix Real v6, then animates it with ReferenceNet. The first frame uses 30 Euler steps at CFG 7.5. Video generation uses 10 steps at CFG 3.5.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [publisher's weights](https://huggingface.co/TMElyralab/MuseV/tree/740152c82f8d10409656034b8c857d34d21ab4e0) into the Hugging Face cache.

```bash
bash tianyi/platforms/MLU_590/musev/run.sh --prompt "A paper boat drifting down a stream" \
    --seed 42 --output /outputs/musev.mp4
```

The clip has 12 frames at 512 × 320 and 12 fps. Generation uses FP16 and the MLU build of xFormers.

## VBench

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model musev
```

The evaluator generates clips for the same 15 prompts and seeds (42–56) as the A100 run. The mean across 16 dimensions was 0.706871 on MLU590 and 0.711341 on A100.
