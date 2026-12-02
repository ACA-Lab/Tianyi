# SkyReels V2 DF 14B 540p

The BF16 denoiser runs with an FP32 VAE, VAE tiling and a UniPC scheduler at flow shift 8. Diffusion Forcing uses streamed single-block offload. The evaluation used 50 steps, guidance 6 and 960 × 544 video at 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V2-DF-14B-540P-Diffusers/tree/34d48e4314e985069934d2f43d397f48aa566fd3)

```sh
bash tianyi/models/skyreels_v2_df_14b_540p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels_v2_df_14b_540p/sample.mp4
```

Run `M001885-t2v-06` produced 15 decodable videos of 97 frames each. Its mean over the 16 VBench dimensions was **0.669347**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v2_df_14b_540p
```
