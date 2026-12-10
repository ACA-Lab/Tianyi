# DSINE

Estimate surface normals with DSINE v02 and its EfficientNet-B5 encoder. Supply the RGB image and its 3 × 3 camera intrinsic matrix. The model returns an H × W × 3 array of camera-space normals. [Checkpoint](https://huggingface.co/dylanebert/DSINE/tree/1acfe831eda85f55c7bc1b30cae0571cedd34e25)

The authors distribute DSINE under an individual research licence from Imperial College London. Running either command downloads the author's unmodified source into the container for that invocation. [Author licence](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE)

Example inputs · [room-rgb.jpg](room-rgb.jpg) · [room-camera.npy](room-camera.npy)

The rendered room is paired with its camera intrinsics.

```sh
bash tianyi/models/dsine/run.sh --image /workspace/tianyi/models/dsine/room-rgb.jpg --intrinsics /workspace/tianyi/models/dsine/room-camera.npy --output /outputs/normals.npy
python3 evaluation/dsine_normals/evaluate.py --model dsine
```

One A100 scored the 100 NYUv2 test frames with a mean angular error of **16.077906386372423°**. The measurement used DSINE, made available under licence from Imperial College London. Gwangbin Bae and Andrew J. Davison, “Rethinking Inductive Biases for Surface Normal Estimation,” CVPR 2024. [Evaluation](../../../evaluation/dsine_normals/README.md) · [Authors](https://github.com/baegwangbin/DSINE)

The licence gives the following notice for the BSD elements: “Copyright as indicated in the header of the individual element of the Software. All rights reserved.” [DSINE software licence](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE#L186-L190)
