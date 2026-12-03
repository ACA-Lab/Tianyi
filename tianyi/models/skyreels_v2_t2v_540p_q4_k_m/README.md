# SkyReels-V2 T2V 540P Q4_K_M

Generate 97-frame clips at 960 × 544 and 24 fps on one A100. This workflow loads the quantized transformer, FP16 UMT5 and the Wan2.1 VAE. It samples with 50 steps, CFG 6.0, shift 8.0, and uni_pc/simple, then decodes with tiled VAE and exports the WebP frames as H.264. [Publisher checkpoint](https://huggingface.co/wsbagnsv1/SkyReels-V2-T2V-14B-540P-GGUF/blob/3681e146e0bfd11288e4f5fbe8c3234b78395dd0/Skywork-SkyReels-V2-T2V-14B-540P-Q4_K_M.gguf) · [Video components](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d/split_files) · [Workflow](workflow.json)

```sh
bash tianyi/models/skyreels_v2_t2v_540p_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels_v2_t2v_540p_q4_k_m/video.mp4
```

Run `M002257-skyreels-vbench15-20261123` decoded all 15 clips. Its `vbench_macro_mean_16_proxy_97f_1of5` was **0.596312** over 16 dimensions, using one video per prompt in place of the benchmark’s five-sample setting. Review of the archived middle frames found strong banding and unnatural saturation on multiple samples. Sample 006 appeared largely abstract. [Frozen evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v2_t2v_540p_q4_k_m
```
