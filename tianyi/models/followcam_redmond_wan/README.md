# FollowCam Redmond

FollowCam Redmond adds tracking camera motion to Wan2.2 text-to-video generation.

## Inference

The first run downloads Wan2.2 and both adapters from Hugging Face. Each denoiser uses its own FollowCam LoRA at scale 1.0. The pipeline uses BF16 weights, tiled VAE decoding and model CPU offload. Each prompt produces 81 frames at 832 × 480 with 40 UniPC steps, guidance 5.0 and a CPU generator. [Author adapters](https://huggingface.co/artificialguybr/FollowCam-Redmond-WAN2-T2V-14B/tree/b572fd620de638dd71ed33aef3f201a85c48f227)

```sh
bash tianyi/models/followcam_redmond_wan/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/followcam_redmond_wan/sample.mp4
```

## Evaluation

[VBench](../../../evaluation/vbench_t2v/README.md) scores 15 clips at 16 fps, generated with seeds 42–56. The reported score averages 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model followcam_redmond_wan
```
