# SHARP CoreML CUDA companion

This entry point uses the [official Apple SHARP checkpoint](https://huggingface.co/apple/Sharp) corresponding to the CUDA companion in the archived A100 run. The inference command accepts the calibrated focal length and writes a Gaussian scene in PLY format.

Example input · [castle.jpg](castle.jpg)

```bash
tianyi/models/sharp_coreml_cuda/run.sh \
  --image /workspace/tianyi/models/sharp_coreml_cuda/castle.jpg --focal-pixels 1446.165 --output /outputs/scene.ply

python -m evaluation.sharp_dtu.evaluate
```

The separate evaluation uses DTU scan103 view 15 as input and view 23 as the held-out target. It fits scale using source-view depth and measures target sRGB PSNR only on pixels with rendered alpha above 0.1. The archived CUDA proxy scored **14.851389 dB** with 88.78% target pixel coverage.
