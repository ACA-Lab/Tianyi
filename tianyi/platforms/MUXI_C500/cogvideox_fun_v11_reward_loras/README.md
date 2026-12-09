# CogVideoX-Fun V1.1 Reward LoRAs on MetaX C500

These four adapters tune the CogVideoX-Fun video generator with HPS or MPS
feedback. Both platforms use BF16 denoising, FP32 VAE decoding and LoRA strength
0.7. Each prompt produces 49 frames at 512 × 512 and 8 fps with 50 DDIM steps and
guidance 7. [Reward LoRAs](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-Reward-LoRAs/tree/bf8be496445f7c2112aa5cdadcc0774edc767ec9)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Choose `2b_HPS`, `2b_MPS`, `5b_HPS`, or `5b_MPS`. The launcher downloads the
selected adapter and its base on first use.

```sh
bash tianyi/platforms/MUXI_C500/cogvideox_fun_v11_reward_loras/run.sh \
  --variant 2b_HPS --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/swimming.mp4
```

The VBench evaluation runs all four variants on the same 15 prompts as A100.
The accepted mean was **0.659557** on C500 and **0.677750** on A100. The `5b_MPS`
variant alone had a 5.047% relative gap. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_fun_v11_reward_loras
```
