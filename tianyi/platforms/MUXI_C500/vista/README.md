# Vista on MetaX C500

Vista predicts future driving frames from a starting image. It uses the same
published Vista checkpoint and OpenCLIP image encoder on C500 and A100,
with FP16 denoising, model offload and 50 Euler EDM steps.
[Author code and weights](https://github.com/OpenDriveLab/Vista)

## Inference

Build the shared C500 image, select the allocated render node and put the
starting image in `outputs`. The launcher downloads the pinned weights.
[C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/vista/run.sh \
  --image /outputs/road.jpg --seed 42 --output-dir /outputs/vista
```

## Evaluation

The evaluator downloads frames from 15 fixed Virtual KITTI 2 sequences. It
supplies the first frame of each sequence and scores predictions for the
next 24 frames.
[Virtual KITTI 2 evaluation](../../../../evaluation/vkitti2_future/README.md)

```sh
python3 -m evaluation.vkitti2_future.evaluate_MUXIC500
```
