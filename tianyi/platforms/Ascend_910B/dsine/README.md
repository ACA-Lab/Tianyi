# DSINE on Ascend 910B

Each run fetches the [authors’ source](../../../models/dsine/) under the Imperial College London individual research licence. The [checkpoint](https://huggingface.co/dylanebert/DSINE/tree/1acfe831eda85f55c7bc1b30cae0571cedd34e25) and [NYUv2 frames](../../../../evaluation/dsine_normals/) download on demand.

```sh
bash tianyi/platforms/Ascend_910B/dsine/run.sh --image /workspace/tianyi/models/dsine/room-rgb.jpg --intrinsics /workspace/tianyi/models/dsine/room-camera.npy --output /outputs/normals.npy
python3 evaluation/dsine_normals/evaluate_ascend910b.py --model dsine
```

Mean angular error on 100 NYUv2 frames was 16.0781° on 910B and 16.0779° on A100.
