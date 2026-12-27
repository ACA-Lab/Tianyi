# MASt3R on Ascend 910B

[MASt3R](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) estimates the relative camera pose of two images.

```bash
frames=/workspace/tianyi/models/mast3r
bash tianyi/platforms/Ascend_910B/mast3r/run.sh --images "$frames/kitchen-00.jpg" "$frames/kitchen-08.jpg" --output /outputs/poses.jsonl
```

[Measure AUC@30° on 40 image pairs from 10 CO3D scenes](../../../../evaluation/mast3r_co3d/).

```bash
python3 -m evaluation.mast3r_co3d.evaluate_ascend910b
```
