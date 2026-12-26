# Video-As-Prompt CogVideoX-5B on MetaX C500

Video-As-Prompt CogVideoX-5B (M000299) animates an image with motion from a fixed publisher clip. C500 and A100 use the same BF16 model, 50 denoising steps, dynamic guidance starting at 6, and model CPU offload. The pipeline writes 49 frames at 720 × 480 and 16 fps. The launcher downloads the checkpoint and reference clip. [Publisher’s checkpoint](https://huggingface.co/ByteDance/Video-As-Prompt-CogVideoX-5B/tree/437f6f90d2d506e32a62389e7dbcd3d02b9de5e5) · [Reference clip](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/assets/videos/demo/object-725.mp4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).

Example input · [bear.jpg](../../../models/video_as_prompt_cogvideox_5b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/video_as_prompt_cogvideox_5b/run.sh \
  --image /workspace/tianyi/models/video_as_prompt_cogvideox_5b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model video_as_prompt_cogvideox_5b
```

The archived C500 run scored **0.843011** over 15 videos and ten VBench-I2V dimensions. [Evaluation](../../../../evaluation/vbench_i2v)
