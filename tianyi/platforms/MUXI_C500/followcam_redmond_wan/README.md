# FollowCam Redmond on MetaX C500

[FollowCam Redmond](https://huggingface.co/artificialguybr/FollowCam-Redmond-WAN2-T2V-14B)
adds tracking shots to Wan2.2. The high- and low-noise transformers each load
their own LoRA at strength 1.0. Both use BF16 weights. On C500 the high-noise
input projection accumulates in FP32 and rounds its output to BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)
and both FollowCam adapters from Hugging Face. The pipeline uses model CPU
offload and tiled VAE decoding.

```sh
bash tianyi/platforms/MUXI_C500/followcam_redmond_wan/run.sh \
  --prompt "a person swimming in ocean" --seed 42 \
  --output /outputs/followcam.mp4
```

The clip has 81 frames at 832 × 480 and 16 fps. Sampling uses 40 UniPC
steps and guidance 5.0.

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with CPU seeds 42–56 and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model followcam_redmond_wan
```
