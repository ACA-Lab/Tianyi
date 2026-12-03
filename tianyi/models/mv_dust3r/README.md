# MV-DUSt3R

Reconstruct point maps for eight RGB views with the original MVD checkpoint. The author demo reorders views around the first frame and predicts all points in its reference coordinates. The NPZ contains point maps and confidence for each view. [Checkpoint](https://huggingface.co/Zhenggang/MV-DUSt3R/tree/7f4ae79613eb487c5b06b73ef14169903286e0ef) · [Author implementation and licenses](https://github.com/facebookresearch/mvdust3r/tree/18872ead676beac7af4a919fd7e02f5d1673c2b5)

```sh
bash tianyi/models/mv_dust3r/run.sh --images /outputs/frame{0..7}.png --output /outputs/points.npz
python3 evaluation/seven_scenes_reference/evaluate.py --model mv_dust3r
```

The single-A100 evaluation used eight Chess test frames to reconstruct one reference frame. Its scale-aligned depth AbsRel was **0.0522209107875824** over 43,812 valid pixels. [Evaluation](../../../evaluation/seven_scenes_reference/README.md)
