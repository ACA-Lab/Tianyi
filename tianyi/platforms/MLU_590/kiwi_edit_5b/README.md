# Kiwi-Edit 5B (M001159)

Kiwi-Edit runs on MLU in BF16. The benchmark uses the original LOVEU target captions and scores every frame with PickScore v1.

```bash
bash tianyi/platforms/MLU_590/kiwi_edit_5b/run.sh --video /outputs/input.mp4 --prompt 'Apply a watercolor style' --output /outputs/edit.mp4
python3 evaluation/kiwi_loveu/evaluate_MLU590.py --model kiwi_edit_5b
```

The archived PickScore was **19.253478** over 15 clips and 695 frames, with equal weight per clip.
