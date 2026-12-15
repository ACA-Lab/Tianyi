# SkyReels V2 T2V 14B 720p on MLU590

SkyReels turns a prompt into 121 frames at 1280 × 720 and 24 fps.
The transformer moves to the MLU in groups of eight blocks.
The MLU runs the denoiser in BF16 and the VAE in FP32. Both platforms use
50 UniPC steps, guidance 6 and flow shift 8.

## Inference

Run from the repository root. The first run downloads the
[checkpoint and tokenizer](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P-Diffusers/tree/b07940972bf0efad02694755022931e469430e96).

```sh
bash tianyi/platforms/MLU_590/skyreels_v2_t2v_14b_720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model skyreels_v2_t2v_14b_720p
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56 and reports the mean of 16 dimensions.
