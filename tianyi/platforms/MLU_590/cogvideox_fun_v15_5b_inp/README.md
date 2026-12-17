# CogVideoX-Fun V1.5 5B InP on MLU590

[CogVideoX-Fun V1.5 5B InP](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP/tree/85e5c23b6e864261d86dd9f26cd1cd96621d811e) can generate a video from text alone. The [VideoX-Fun pipeline](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/videox_fun/pipeline/pipeline_cogvideox_fun_inpaint.py) uses an empty video and mask. Temporal patch alignment expands the example's 49 frames to 53 at 672 × 384 and 8 fps.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The runner downloads the checkpoint from Hugging Face and uses the [A100 sampling settings](../../../models/cogvideox_fun_v15_5b_inp/config.json) with 50 CogVideoX DDIM steps and guidance 6. One MLU590 runs the BF16 denoiser and FP32 VAE. Inactive components move to host memory between stages.

```sh
bash tianyi/platforms/MLU_590/cogvideox_fun_v15_5b_inp/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/cogvideox.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model cogvideox_fun_v15_5b_inp
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56. The CPU scorer averages 16 dimensions. A100 scored **0.676582** and MLU590 scored **0.642844**.
