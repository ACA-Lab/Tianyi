# CogVideoX-Fun V1.5 HPS2.1 Reward LoRA

The scored checkpoint applies the HPS2.1 adapter at strength 0.7 on the V1.5 5B InP base. It generates 85 frames at 512 × 512, with 50 steps and guidance 7. This score applies to the HPS2.1 weights. The single-A100 text-to-video run uses CogVideoX DDIM, a BF16 denoiser, a float32 VAE and model CPU offload. The upstream video writer saves the result at 8 fps. [Checkpoint](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-Reward-LoRAs/tree/0a15aba363449e08f24cf713190b55255c3fd444) · [VideoX-Fun pipeline](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/videox_fun/pipeline/pipeline_cogvideox_fun_inpaint.py)

```sh
bash tianyi/models/cogvideox_fun_v15_hps21/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

The 15 frozen text prompts produced a 16-dimension VBench macro mean of **0.6692137873190871**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_fun_v15_hps21
```
