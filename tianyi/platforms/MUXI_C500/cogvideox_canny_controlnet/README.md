# CogVideoX 2B Canny ControlNet on MetaX C500

The Canny ControlNet guides CogVideoX video generation with a sequence of edge maps. Both runners use BF16, a seeded CPU generator, 50 DPM steps with `trailing` timestep spacing and dynamic CFG at guidance 6. ControlNet weight is 0.8 during the first half of denoising. [ControlNet](https://huggingface.co/TheDenk/cogvideox-2b-controlnet-canny-v1/tree/e65001a48a3e59c5bfa7e2dea355f06025e0fdc9) · [Base checkpoint](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The model writes a video at 8 fps.

Example input · [canny-frames](../../../models/cogvideox_canny_controlnet/canny-frames/)

```sh
bash tianyi/platforms/MUXI_C500/cogvideox_canny_controlnet/run.sh \
  --control-frames /workspace/tianyi/models/cogvideox_canny_controlnet/canny-frames \
  --prompt 'A winding road through hills.' \
  --seed 42 --output /outputs/cogvideox.mp4
```

The ten-clip REDS evaluation measured edge F1 **0.11463** on C500 and **0.11836** on A100. [REDS evaluation](../../../../evaluation/reds_cogvideox_canny/README.md)

```sh
python3 -m evaluation.reds_cogvideox_canny.evaluate_MUXIC500
```
