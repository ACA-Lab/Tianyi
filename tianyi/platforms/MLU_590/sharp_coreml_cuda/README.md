# SHARP CoreML companion on MLU590

The SHARP companion turns a single calibrated image into a 3D Gaussian scene.
It uses the same Apple checkpoint and predictor as the A100 companion and
writes a PLY file. Supply the focal length in pixels for the input resolution.
[Apple checkpoint](https://huggingface.co/apple/Sharp/tree/50753d96c1f7ad0bae4184ddfb6aa98bca975f29)

Example input · [castle.jpg](../../../models/sharp_coreml_cuda/castle.jpg)

```bash
MLU_CARD=0 tianyi/platforms/MLU_590/sharp_coreml_cuda/run.sh \
  --image /workspace/tianyi/models/sharp_coreml_cuda/castle.jpg \
  --focal-pixels 1446.165 --output /outputs/scene.ply
```

```bash
MLU_CARD=0 python3 evaluation/sharp_dtu/evaluate_MLU590.py --model sharp_coreml_cuda
```

The DTU evaluation uses view 15 of scan 103 to reconstruct the scene and fit
its scale. It renders view 23 and measures sRGB PSNR where the rendered alpha
exceeds 0.1. The evaluation downloads the pinned DTU training archive and
extracts the two RGB images, two cameras and source depth map.
[DTU dataset](https://huggingface.co/datasets/saic3d/dtu_training/tree/333e084ff4deeedaf0638a2c7ba4519ba349610c)
