# MoviiGen1.1 Q4_K_M

Generate 81-frame clips at 1280 × 720 and 16 fps on one A100. This workflow loads the quantized transformer, FP16 UMT5 and the Wan2.1 VAE. It samples with 40 steps, CFG 5.0, shift 5.0, and uni_pc/simple, then decodes with tiled VAE and exports the WebP frames as H.264. [Publisher checkpoint](https://huggingface.co/wsbagnsv1/MoviiGen1.1-GGUF/blob/4d5d13fca60d24c5604693ef7ab0c06ef786a4f1/MoviiGen1.1-Q4_K_M.gguf) · [Video components](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d/split_files) · [Workflow](workflow.json)

```sh
bash tianyi/models/moviigen_1_1_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/moviigen_1_1_q4_k_m/video.mp4
```

Run `M002255-t2v-vbench15-20261123-01` decoded all 15 clips. Its `vbench_macro_mean_16_proxy_81f_1of5` was **0.721555** over 16 dimensions, using one video per prompt in place of the benchmark’s five-sample setting. [Frozen evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model moviigen_1_1_q4_k_m
```
