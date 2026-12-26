# Video-As-Prompt CogVideoX-5B on MLU590

Video-As-Prompt transfers motion from the author's reference clip to a reference image. The CogVideoX-5B workflow produces 49 frames at 720 × 480 and 16 fps. It uses BF16, 50 denoising steps and dynamic guidance starting at 6. The author's Diffusers fork runs on one MLU590 with model CPU offload. [Checkpoint](https://huggingface.co/ByteDance/Video-As-Prompt-CogVideoX-5B/tree/437f6f90d2d506e32a62389e7dbcd3d02b9de5e5)

Example input · [bear.jpg](../../../models/video_as_prompt_cogvideox_5b/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/video_as_prompt_cogvideox_5b/run.sh \
  --image /workspace/tianyi/models/video_as_prompt_cogvideox_5b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/video.mp4
```

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model video_as_prompt_cogvideox_5b
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) scores 15 clips. With matching inference settings, the A100 and MLU590 scores were 0.84007 and 0.85519.
