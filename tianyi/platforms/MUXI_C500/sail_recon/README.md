# SAIL-Recon on MetaX C500

SAIL-Recon estimates world-to-camera poses from ordered images of a scene.
The C500 path retains the same BF16 autocast, key-value cache and camera
decoder as A100. It evaluates masked attention in blocks of 512 query rows
while retaining the full keys, values and mask.
[Checkpoint](https://huggingface.co/HKUST-SAIL/SAIL-Recon/tree/a1a19b873cef76e1869a6e6e53aef308254cb3bc)

## Inference

Build the shared C500 image, select the allocated render node and pass the
images in viewing order. The first run downloads the checkpoint.
[C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [kitchen-00.jpg](../../../models/sail_recon/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/sail_recon/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sail_recon/run.sh \
  --images /workspace/tianyi/models/sail_recon/kitchen-00.jpg \
           /workspace/tianyi/models/sail_recon/kitchen-08.jpg \
  --output /outputs/poses.npz
```

## Evaluation

Both platforms use the same 50 CO3D scenes with eight views per scene. The
evaluator scores relative camera pose over 1,400 pairs.
[CO3D pose evaluation](../../../../evaluation/co3d_sail_recon/README.md)

```sh
python3 -m evaluation.co3d_sail_recon.evaluate_MUXIC500
```
