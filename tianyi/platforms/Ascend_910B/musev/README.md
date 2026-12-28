# MuseV ReferenceNet on Ascend 910B

[MuseV](https://huggingface.co/TMElyralab/MuseV) generates 12 frames at 512 × 320 and 12 fps. The checkpoint is for noncommercial research.

```bash
bash tianyi/platforms/Ascend_910B/musev/run.sh --prompt "A paper boat drifting down a stream" --output /outputs/musev.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model musev
```

The 15 [VBench prompts](../../../../evaluation/vbench_t2v/) scored **0.713138** across 16 dimensions.
