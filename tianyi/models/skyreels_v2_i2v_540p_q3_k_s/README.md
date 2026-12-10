# SkyReels-V2 I2V 540P Q3_K_S

Generate 49-frame clips at 832 × 480 and 24 fps on one A100. This workflow loads the quantized transformer, FP16 UMT5 and the Wan2.1 VAE. It samples with 42 steps, CFG 5.0, shift 3.0, and euler/simple, then decodes with tiled VAE and exports the WebP frames as H.264. It uses the original JPEG as both the starting frame and the center-cropped CLIP Vision H reference. [Publisher checkpoint](https://huggingface.co/wsbagnsv1/SkyReels-V2-I2V-14B-540P-GGUF/blob/779be9fe9b780e24db1d8f27799d572eb93235c0/Skywork-SkyReels-V2-I2V-14B-540P-Q3_K_S.gguf) · [Video components](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d/split_files) · [Workflow](workflow.json)

Example input · [reference.jpg](reference.jpg)

```sh
bash tianyi/models/skyreels_v2_i2v_540p_q3_k_s/run.sh --image /workspace/tianyi/models/skyreels_v2_i2v_540p_q3_k_s/reference.jpg --prompt "A brown bear in the water with a fish in its mouth." --seed 42 --output /outputs/skyreels_v2_i2v_540p_q3_k_s/video.mp4
```

Run `M002256-skyreels-i2v15-20261124` decoded all 15 clips. Its `vbench_i2v_macro_mean_10_proxy_49f_1of5` was **0.760449** over 10 dimensions, using one video per prompt in place of the benchmark’s five-sample setting. [Frozen evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model skyreels_v2_i2v_540p_q3_k_s
```
