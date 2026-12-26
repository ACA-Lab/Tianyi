# Video-As-Prompt Wan2.1-14B on MetaX C500

Video-As-Prompt Wan2.1-14B (M000300) applies motion from a fixed publisher clip to a reference image. The shared pipeline streams one BF16 transformer block at a time, preserves FP32 for the image encoder and VAE, and generates 49 frames at 832 × 480 and 16 fps with 50 steps and guidance 5. [Checkpoint](https://huggingface.co/ByteDance/Video-As-Prompt-Wan2.1-14B/tree/f0d6ab4750283dc87befcb8d69f2c487c53305df) · [Reference clip](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/assets/videos/demo/man-534.mp4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).

Example input · [bear.jpg](../../../models/video_as_prompt_wan21_14b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/video_as_prompt_wan21_14b/run.sh \
  --image /workspace/tianyi/models/video_as_prompt_wan21_14b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model video_as_prompt_wan21_14b
```

The C500 run scored **0.846466** over 15 videos and ten VBench-I2V dimensions. [Evaluation](../../../../evaluation/vbench_i2v)
