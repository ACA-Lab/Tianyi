# FollowCam Redmond

The high- and low-noise Wan2.2 denoisers each use their own FollowCam LoRA at scale 1.0. The A100 run used BF16 weights, tiled VAE decoding and model CPU offload. Each prompt produces 81 frames at 832 × 480 with 40 UniPC steps, guidance 5.0 and a CPU generator. [Author adapters](https://huggingface.co/artificialguybr/FollowCam-Redmond-WAN2-T2V-14B/tree/b572fd620de638dd71ed33aef3f201a85c48f227)

```sh
bash tianyi/models/followcam_redmond_wan/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/followcam_redmond_wan/sample.mp4
```

All 15 videos from `M000161-t2v-165` decoded at 16 fps. The mean over the 16 VBench dimensions was **0.694287**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model followcam_redmond_wan
```
