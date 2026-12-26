# AnimateDiff SparseCtrl Scribble on MLU590

SparseCtrl generates a 16-frame clip from a caption and three white-on-black
outlines at frames 0, 8 and 15. This preset pairs the scribble controller with
Realistic Vision 5.1, the v3 motion adapter and motion LoRA. It uses FP16,
25 DEIS steps and guidance 7.5 at 512 × 288 and 8 fps.
[Model](https://huggingface.co/guoyww/animatediff-sparsectrl-scribble/tree/e684fe698719a84cd874620f4f4aa6bbdced7178)

## Inference

Example inputs · [avatar-line.png](../../../models/animatediff_sparsectrl_scribble/avatar-line.png) · [avatar-line-mid.png](../../../models/animatediff_sparsectrl_scribble/avatar-line-mid.png) · [avatar-line-end.png](../../../models/animatediff_sparsectrl_scribble/avatar-line-end.png)

```sh
bash tianyi/platforms/MLU_590/animatediff_sparsectrl_scribble/run.sh \
  --scribbles /workspace/tianyi/models/animatediff_sparsectrl_scribble/avatar-line.png \
              /workspace/tianyi/models/animatediff_sparsectrl_scribble/avatar-line-mid.png \
              /workspace/tianyi/models/animatediff_sparsectrl_scribble/avatar-line-end.png \
  --prompt 'A cartoon character waves.' \
  --output /outputs/cyclist.mp4
```

## Evaluation

```sh
python3 evaluation/davis_scribble/evaluate_MLU590.py --model animatediff_sparsectrl_scribble
```

The evaluator downloads DAVIS 2017 and scores PSNR and block SSIM on 16
decoded frames per sequence across the first 15 validation sequences.
[Dataset and scoring](../../../../evaluation/davis_scribble/README.md)
