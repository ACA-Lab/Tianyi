# CogVideoX 2B Canny ControlNet on MLU590

[TheDenk’s ControlNet](https://github.com/TheDenk/cogvideox-controlnet/tree/e21a4a3407eee8f372373fa1593297d7526caeeb) uses a sequence of edge maps to guide the motion and layout of a video. The first run downloads [CogVideoX 2B](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) and the [Canny weights](https://huggingface.co/TheDenk/cogvideox-2b-controlnet-canny-v1/tree/e65001a48a3e59c5bfa7e2dea355f06025e0fdc9) from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [canny-frames](../../../models/cogvideox_canny_controlnet/canny-frames/)

```sh
bash tianyi/platforms/MLU_590/cogvideox_canny_controlnet/run.sh \
  --control-frames /workspace/tianyi/models/cogvideox_canny_controlnet/canny-frames \
  --prompt 'A winding road through hills.' \
  --seed 42 --output /outputs/cogvideox.mp4
```

The BF16 pipeline runs 50 DPM steps with dynamic guidance 6.0 and ControlNet weight 0.8 for the first half of denoising. It writes a 720 × 480 video at 8 fps.

## Evaluation

The [REDS evaluation](../../../../evaluation/reds_cogvideox_canny/README.md) downloads the validation images, prepares Canny maps for sequences 000–009 and scores all 490 frames. Edge F1 measures how closely the generated edges follow the controls.

```sh
python3 evaluation/reds_cogvideox_canny/evaluate_MLU590.py --model cogvideox_canny_controlnet
```

See `outputs/cogvideox_canny_controlnet/reds-mlu590/edge_fidelity_summary.json` for the mean and per-clip scores.
