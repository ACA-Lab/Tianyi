# CogVideoX-Fun V1.5 5B InP on MetaX C500

CogVideoX-Fun generates a video from a text prompt. The published example requests 49 frames and the model's temporal patch alignment produces 53 frames. C500 and A100 use 672 × 384 at 8 fps, 50 DDIM steps, guidance 6, a BF16 denoiser and a float32 VAE. [Alibaba checkpoint](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP/tree/85e5c23b6e864261d86dd9f26cd1cd96621d811e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/cogvideox_fun_v15_5b_inp/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/sample.mp4
```

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) on the 15 frozen text prompts. The evaluator checks the 53 frames in each clip and reports the mean of 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_fun_v15_5b_inp
```
