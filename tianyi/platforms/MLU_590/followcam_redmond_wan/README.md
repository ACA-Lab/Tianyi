# FollowCam Redmond on MLU590

[FollowCam Redmond](https://huggingface.co/artificialguybr/FollowCam-Redmond-WAN2-T2V-14B/tree/b572fd620de638dd71ed33aef3f201a85c48f227) adds a tracking camera to [Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7). Each denoiser loads its own LoRA at scale 1.0. Both platforms use the same [weights and sampling settings](../../../models/followcam_redmond_wan/config.json).

## Inference

Run from the repository root. The first run downloads the base model and both adapters from Hugging Face. The active model runs on MLU590 while idle components stay in host memory.

```sh
bash tianyi/platforms/MLU_590/followcam_redmond_wan/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/followcam_redmond_wan/sample.mp4
```

The pipeline uses BF16 weights, 40 UniPC steps, guidance 5.0 and tiled VAE decoding. It writes 81 frames at 832 × 480 and 16 fps.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model followcam_redmond_wan
```

The command generates 15 clips with CPU seeds 42–56 and runs [VBench](../../../../evaluation/vbench_t2v/README.md) on CPU. The mean over 16 dimensions was **0.705189** on MLU590 and **0.694287** on A100.
