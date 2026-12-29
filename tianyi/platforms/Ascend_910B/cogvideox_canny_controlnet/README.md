# CogVideoX 2B Canny ControlNet on Ascend 910B

The runner downloads [CogVideoX-2B](https://huggingface.co/zai-org/CogVideoX-2b) and the [Canny ControlNet](https://huggingface.co/TheDenk/cogvideox-2b-controlnet-canny-v1). It reads 49 PNG edge maps in filename order and writes a 720 × 480 video at 8 fps.

```sh
bash tianyi/platforms/Ascend_910B/cogvideox_canny_controlnet/run.sh \
    --control-frames /workspace/tianyi/models/cogvideox_canny_controlnet/canny-frames \
    --prompt 'A winding road through hills.' --seed 42 --output /outputs/cogvideox.mp4
```

The [evaluation](../../../../evaluation/reds_cogvideox_canny/) downloads [REDS](https://huggingface.co/datasets/snah/REDS) and checks the source frames for ten clips. Mean edge F1 was **0.120544**.

```sh
bash tianyi/platforms/Ascend_910B/cogvideox_canny_controlnet/run.sh --evaluate --output-dir /outputs/reds
```
