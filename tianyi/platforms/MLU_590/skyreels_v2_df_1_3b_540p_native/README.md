# SkyReels V2 DF 1.3B on MLU590

SkyReels uses Diffusion Forcing to generate 129 frames at 960 × 544 and
24 fps from a text prompt. It extends a 97-frame window with 17 frames of
overlap. The native pipeline uses 30 steps, guidance 6, shift 8 and TeaCache
at 0.3. The transformer runs in BF16 on one MLU590.

## Inference

Run from the repository root. The first run downloads the
[checkpoint and tokenizer](https://huggingface.co/Skywork/SkyReels-V2-DF-1.3B-540P/tree/1100111771ba2d921f10e76991f54db9f73edb3d).

```sh
bash tianyi/platforms/MLU_590/skyreels_v2_df_1_3b_540p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model skyreels_v2_df_1_3b_540p_native
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56 and reports the mean of 16 dimensions.
