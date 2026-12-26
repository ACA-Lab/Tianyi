# DSINE on MetaX C500

DSINE estimates a surface normal at each pixel from an RGB image and its 3 × 3 camera intrinsic matrix. C500 reuses A100's FP32 DSINE v02 pipeline, including input padding, image normalization, and five normal-refinement iterations. The output is an H × W × 3 NumPy array in camera coordinates. [Published checkpoint](https://huggingface.co/dylanebert/DSINE/tree/1acfe831eda85f55c7bc1b30cae0571cedd34e25)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the checkpoint from Hugging Face and the pinned author code from GitHub. DSINE is made available under licence from Imperial College London. [C500 setup](../whitebox_cartoonizer/README.md) · [Author licence](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE)

Example inputs · [room-rgb.jpg](../../../models/dsine/room-rgb.jpg) · [room-camera.npy](../../../models/dsine/room-camera.npy)

```sh
bash tianyi/platforms/MUXI_C500/dsine/run.sh \
  --image /workspace/tianyi/models/dsine/room-rgb.jpg \
  --intrinsics /workspace/tianyi/models/dsine/room-camera.npy \
  --output /outputs/normals.npy
```

## Evaluation

The evaluator uses 100 fixed NYUv2 frames and their original intrinsics. Mean angular error was **16.078325°** on C500 and **16.077906°** on A100, with equal weight for each frame. [NYUv2 evaluation](../../../../evaluation/dsine_normals/README.md)

```sh
python3 -m evaluation.dsine_normals.evaluate_MUXIC500 --model dsine
```
