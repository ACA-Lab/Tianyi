# CogVideoX-Fun V1.5 HPS2.1

This text-to-video workflow applies the
[HPS2.1 reward adapter](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-Reward-LoRAs/tree/0a15aba363449e08f24cf713190b55255c3fd444)
at strength 0.7 to the [5B InP base](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP/tree/85e5c23b6e864261d86dd9f26cd1cd96621d811e).
On MLU590 it generates 85 frames at 512 × 512 and 8 fps using CogVideoX DDIM,
50 steps, guidance 7, BF16 denoising, SDPA and FP32 VAE decoding.

```sh
bash tianyi/platforms/MLU_590/cogvideox_fun_v15_hps21/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

The 15 frozen VBench prompts produced a 16-dimension mean of 0.675487 on MLU590.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model cogvideox_fun_v15_hps21
```
