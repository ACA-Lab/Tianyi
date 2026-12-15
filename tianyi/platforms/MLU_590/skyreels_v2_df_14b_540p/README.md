# SkyReels V2 DF 14B 540p on MLU590

SkyReels turns a prompt into 97 frames at 960 × 544 and 24 fps.
Diffusion Forcing streams one transformer block at a time from host memory.
The MLU runs the denoiser in BF16 and the VAE in FP32. Both platforms use
50 UniPC steps, guidance 6 and flow shift 8.

## Inference

Run from the repository root. The first run downloads the
[checkpoint and tokenizer](https://huggingface.co/Skywork/SkyReels-V2-DF-14B-540P-Diffusers/tree/34d48e4314e985069934d2f43d397f48aa566fd3).

```sh
bash tianyi/platforms/MLU_590/skyreels_v2_df_14b_540p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model skyreels_v2_df_14b_540p
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56 and reports the mean of 16 dimensions.
