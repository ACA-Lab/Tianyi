# SkyReels V2 T2V 14B 720p

The BF16 denoiser runs with an FP32 VAE, VAE tiling and a UniPC scheduler at flow shift 8. The text-to-video pipeline offloads eight blocks at a time. The evaluation used 50 steps, guidance 6 and 1280 × 720 video at 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P-Diffusers/tree/b07940972bf0efad02694755022931e469430e96)

```sh
bash tianyi/models/skyreels_v2_t2v_14b_720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels_v2_t2v_14b_720p/sample.mp4
```

Run `M001891-t2v-05` produced 15 decodable videos of 121 frames each. Its mean over the 16 VBench dimensions was **0.683843**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v2_t2v_14b_720p
```
