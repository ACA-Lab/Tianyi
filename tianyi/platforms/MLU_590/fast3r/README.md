# Fast3R ViT-Large 512 on MLU590

Fast3R estimates camera poses and focal lengths from a set of images. The launcher downloads the pinned checkpoint from Hugging Face and uses the author's 512-pixel loader and 100 PnP iterations. Attention uses BF16 on both platforms. [Checkpoint](https://huggingface.co/jedyang97/Fast3R_ViT_Large_512/tree/a2c770b768ceb3a53c36c4f7a3619db0413dc3a1) · [Author source](https://github.com/facebookresearch/fast3r/tree/33104d4b5b8df43795ecded236194958bbdac572)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/fast3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/fast3r/kitchen-08.jpg)

```bash
bash tianyi/platforms/MLU_590/fast3r/run.sh \
  --images /workspace/tianyi/models/fast3r/kitchen-00.jpg \
           /workspace/tianyi/models/fast3r/kitchen-08.jpg \
  --output /outputs/cameras.npz
```

## Evaluation

```bash
python3 evaluation/co3d_fast3r/evaluate_MLU590.py --model fast3r
```

The evaluator downloads the same 50 CO3D scenes as A100. Each scene has eight views and contributes 28 camera pairs to the AUC@30° score. The output directory contains pose arrays and `metrics.json`. [CO3D subset](../../../../evaluation/co3d_pose/README.md)
