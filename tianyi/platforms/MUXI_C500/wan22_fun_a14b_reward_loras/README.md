# Wan2.2-Fun Reward LoRAs on MetaX C500

The HPS2.1 Reward LoRAs adapt Wan2.2-Fun A14B InP for text-to-video generation.
Both launchers apply the high- and low-noise LoRAs at scale 0.5 and use BF16,
50 flow-matching steps, guidance 6, and fresh TeaCache state for each clip.
The output has 81 frames at 832 × 480 and 16 fps.
[Base checkpoint](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP/tree/2d27b954ae261511085d2c98365729b15d2a235a) · [Reward LoRAs](https://huggingface.co/alibaba-pai/Wan2.2-Fun-Reward-LoRAs/tree/98ccd8617f3101dc7ca388510dd7e65f5f42d91c)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node.

```sh
bash tianyi/platforms/MUXI_C500/wan22_fun_a14b_reward_loras/run.sh \
  --prompt 'a brown bear in the water' --seed 42 --output /outputs/reward-lora.mp4
```

The separate VBench evaluation uses 15 frozen prompts and reports the mean
of 16 dimension scores.
[Evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_fun_a14b_reward_loras
```
