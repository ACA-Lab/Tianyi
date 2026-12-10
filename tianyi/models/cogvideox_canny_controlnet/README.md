# CogVideoX 2B Canny ControlNet

Generate a 49-frame, 720 × 480 video from Canny edge frames on one A100. Inference uses BF16, 50 DPM steps, dynamic CFG with guidance 6.0, and ControlNet weight 0.8 during the first half of denoising. [Author source](https://github.com/TheDenk/cogvideox-controlnet/tree/e21a4a3407eee8f372373fa1593297d7526caeeb) · [ControlNet](https://huggingface.co/TheDenk/cogvideox-2b-controlnet-canny-v1/tree/e65001a48a3e59c5bfa7e2dea355f06025e0fdc9) · [Base checkpoint](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01)

Example input · [canny-frames](canny-frames/)

```bash
bash scripts/run_a100.sh a100-cu124-cogvideox-canny python -m tianyi.models.cogvideox_canny_controlnet.infer \
    --control-frames /workspace/tianyi/models/cogvideox_canny_controlnet/canny-frames --prompt 'A winding road through hills.' \
    --seed 42 --output /outputs/cogvideox.mp4
```

The input directory contains 49 PNG edge maps in frame order. The output runs at 8 fps. [REDS evaluation](../../../evaluation/reds_cogvideox_canny/README.md)
