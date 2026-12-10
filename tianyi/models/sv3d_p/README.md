# SV3D_p

Generate a 21-frame orbit from a segmented RGBA image and a list of 21 azimuths and elevations in degrees. The final camera position is the input orientation. The one-A100 workflow uses 20 denoising steps and 576 × 576 frames. [Author implementation](https://github.com/Stability-AI/generative-models/tree/e8cd657656fa5d61688191730d0e03242bf4ed44) · [Checkpoint](https://huggingface.co/stabilityai/sv3d/tree/31213729b4314a44b574ce7cc2d0c28356f097ed)

Accept the checkpoint terms on Hugging Face and set `HF_TOKEN` for the first download.

Example inputs · [mug.png](mug.png) · [orbit.json](orbit.json)

```bash
GPU_ID=0 tianyi/models/sv3d_p/run.sh \
  --image /workspace/tianyi/models/sv3d_p/mug.png --camera /workspace/tianyi/models/sv3d_p/orbit.json \
  --seed 42 --output-dir /outputs/sv3d
```

The sampler writes `generated.mp4`. See the [GSO-15 evaluation](../../../evaluation/sv3d_gso15/) for the published camera paths and scoring.
