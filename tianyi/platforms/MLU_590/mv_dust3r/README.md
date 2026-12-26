# MV-DUSt3R on MLU590

MV-DUSt3R reconstructs point maps from eight ordered RGB views. The launcher
writes the reference and seven other point maps with their confidence arrays
to an NPZ file, using the author's view order and FP32 with TF32 matmul.
[Checkpoint](https://huggingface.co/Zhenggang/MV-DUSt3R/tree/7f4ae79613eb487c5b06b73ef14169903286e0ef) · [Author source](https://github.com/facebookresearch/mvdust3r/tree/18872ead676beac7af4a919fd7e02f5d1673c2b5)

## Inference

Save the eight views as `outputs/views/0.png` through `outputs/views/7.png`. The first view sets the reference frame.

```bash
bash tianyi/platforms/MLU_590/mv_dust3r/run.sh \
  --images /outputs/views/0.png /outputs/views/1.png /outputs/views/2.png \
    /outputs/views/3.png /outputs/views/4.png /outputs/views/5.png \
    /outputs/views/6.png /outputs/views/7.png \
  --output /outputs/points.npz
```

## Evaluation

```sh
python3 evaluation/seven_scenes_reference/evaluate_MLU590.py --model mv_dust3r
```

The evaluator downloads eight fixed Chess views from 7-Scenes and scores the
reference depth after median-scale alignment.
[7-Scenes evaluation](../../../../evaluation/seven_scenes_reference/README.md)
