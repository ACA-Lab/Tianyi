# SkyReels V1 Hunyuan T2V on MetaX C500

[SkyReels V1](https://github.com/SkyworkAI/SkyReels-V1) turns a prompt into a 97-frame video at 960 × 544 and 24 fps. One C500 runs the [A100 sampling settings](../../../models/skyreels_v1_hunyuan_t2v/config.json) with 30 steps, guidance 6 and embedded guidance 1. The transformer and Llama encoder use TorchAO FP8 weights with BF16 computation and CPU offload.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) on a host with AVX-512F and AVX-512DQ and [select one C500](../README.md#setup).

Run this command once on an A100 to capture rounding for initial noise, normalization and timestep embeddings. The tables are independent of the prompt and seed.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.skyreels_v1_hunyuan_t2v.capture
```

Copy `outputs/a100-trig.npz`, `outputs/ctm/rsqrt.raw` and `outputs/skyreels-frequencies.f32` to the same paths on the C500 host. The first run downloads the [SkyReels transformer](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-T2V) and [HunyuanVideo components](https://huggingface.co/hunyuanvideo-community/HunyuanVideo).

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v1_hunyuan_t2v/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v1_hunyuan_t2v
```

[VBench](../../../../evaluation/vbench_t2v/MUXI_C500.md#skyreels-v1-hunyuan-t2v-on-metax-c500) scores 15 videos across 16 dimensions.
