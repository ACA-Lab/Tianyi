# Wan2.1 Fun V1.1 1.3B Control Camera on MetaX C500

Wan2.1 Fun Control Camera generates a video from a prompt and a camera trajectory.
This text-to-video run uses the [Pan Left trajectory](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/Pan_Left.txt)
without a starting image. The [A100 settings](../../../models/wan21_fun_v11_1_3b_control_camera/config.json)
produce 81 frames at 832 × 480 and 16 fps using BF16, 50 flow-matching steps and guidance 6.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.
The launcher enables the A100-compatible random generator and downloads the
[weights](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control-Camera/tree/ec24a603095af84616122a2ac309ffd3c82f869d)
on first use. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_v11_1_3b_control_camera/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/pan-left.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates
15 clips with seeds 42–56 and reports the mean of 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_v11_1_3b_control_camera
```
