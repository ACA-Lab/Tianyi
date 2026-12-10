# DreamMat

DreamMat generates a product image conditioned on depth, view-space normals and six material lighting renders. The launcher uses the CUDA 12.4 A100 image and fetches the pinned SD 2.1 and ControlNet weights from Hugging Face.

Example input · [sphere-controls](sphere-controls/)

```bash
GPU_ID=0 tianyi/models/dreammat/run.sh \
    --controls /workspace/tianyi/models/dreammat/sphere-controls \
    --prompt "Photorealistic studio rendering of a glazed ceramic sphere" \
    --output outputs/dreammat/sample.png
```

The [GSO evaluator](../../../evaluation/gso_dreammat/) prepares controls in this layout.
