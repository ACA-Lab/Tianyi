# Fast3R ViT-Large 512

Fast3R recovers camera poses from multiple views. The archived evaluation used one A100, FP32, the author's 512-pixel loader and 100 PnP iterations. The first view's global point map provides the initial focal estimate.

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```bash
bash tianyi/models/fast3r/run.sh --images /workspace/tianyi/models/fast3r/kitchen-00.jpg /workspace/tianyi/models/fast3r/kitchen-08.jpg \
    --output /outputs/cameras.npz
python3 -m evaluation.co3d_fast3r.evaluate --model fast3r
```

On the fixed CO3D subset, the run scored **0.910553 AUC@30°** across 50 scenes. Each scene contributes 28 pose pairs from eight views. Fast3R is distributed under the FAIR Noncommercial Research License. [Meta Fast3R source](https://github.com/facebookresearch/fast3r/tree/33104d4b5b8df43795ecded236194958bbdac572) · [Author license](https://github.com/facebookresearch/fast3r/blob/33104d4b5b8df43795ecded236194958bbdac572/LICENSE) · [Checkpoint](https://huggingface.co/jedyang97/Fast3R_ViT_Large_512/tree/a2c770b768ceb3a53c36c4f7a3619db0413dc3a1) · [CO3D subset](../../../evaluation/co3d_pose/README.md)
