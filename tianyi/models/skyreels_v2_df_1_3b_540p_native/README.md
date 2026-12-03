# SkyReels V2 DF 1.3B 540P

Generate 129 frames at 960 × 544 and 24 fps on one A100. The native diffusion-forcing pipeline runs 30 steps with a 97-frame base window, a 17-frame overlap and TeaCache threshold 0.3 with retention steps. The A100 run used FlashAttention 2.7.4.post1. [Published weights](https://huggingface.co/Skywork/SkyReels-V2-DF-1.3B-540P/tree/1100111771ba2d921f10e76991f54db9f73edb3d) · [Sampling arguments](config.json)

```bash
bash tianyi/models/skyreels_v2_df_1_3b_540p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels_v2_df_1_3b_540p_native/sample.mp4
```

All 15 frozen clips decoded. The VBench T2V mean across 16 dimensions was **0.671135**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v2_df_1_3b_540p_native
```
