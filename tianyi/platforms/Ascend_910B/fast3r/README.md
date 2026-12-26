# Fast3R ViT-Large 512 on Ascend 910B

[Fast3R ViT-Large 512](https://huggingface.co/jedyang97/Fast3R_ViT_Large_512/) estimates camera poses and focal lengths from multiple views.

```bash
frames=/workspace/tianyi/models/fast3r
bash tianyi/platforms/Ascend_910B/fast3r/run.sh --images "$frames/kitchen-00.jpg" "$frames/kitchen-08.jpg" --output /outputs/cameras.npz
```

[Measure AUC@30° over 50 CO3D scenes](../../../../evaluation/co3d_fast3r/).

```bash
python3 -m evaluation.co3d_fast3r.evaluate_ascend910b --model fast3r
```
