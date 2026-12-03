# CogVideoX-Fun V1.5 5B InP

The pinned example requests 49 frames. Its temporal patch alignment expands that to 53 frames at 672 × 384, with 50 steps and guidance 6. The single-A100 text-to-video run uses CogVideoX DDIM, a BF16 denoiser, a float32 VAE and model CPU offload. The upstream video writer saves the result at 8 fps. [Checkpoint](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP/tree/85e5c23b6e864261d86dd9f26cd1cd96621d811e) · [VideoX-Fun pipeline](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/videox_fun/pipeline/pipeline_cogvideox_fun_inpaint.py)

```sh
bash tianyi/models/cogvideox_fun_v15_5b_inp/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

The 15 frozen text prompts produced a 16-dimension VBench macro mean of **0.676582067903179**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_fun_v15_5b_inp
```
