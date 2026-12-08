# KDTalker on MLU590

KDTalker animates a portrait from a speech recording. Dlib crops the
portrait on CPU, and the audio encoder, 50-step DDIM keypoint model,
and LivePortrait renderer run in FP32 on MLU590. The output is a
25 fps MP4 with the trimmed audio track.
[Model weights](https://huggingface.co/ChaolongYang/KDTalker/tree/9a944da6028cb344bbc17e720f666e7a6f4209ac)

Put the portrait and recording in `outputs` and run from the repository root.

```bash
tianyi/platforms/MLU_590/kdtalker/run.sh \
  --portrait /outputs/portrait.png --audio /outputs/driving.wav \
  --output /outputs/kdtalker.mp4
```

The evaluation uses the same author demo as A100 and averages the nine
available VBench dimensions. [Evaluation protocol](../../../../evaluation/kdtalker_vbench/README.md)

```bash
python3 evaluation/kdtalker_vbench/evaluate_MLU590.py --model kdtalker
```
