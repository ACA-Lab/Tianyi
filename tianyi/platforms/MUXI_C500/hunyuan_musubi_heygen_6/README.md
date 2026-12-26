# HunyuanVideo HeyGen-6 on MetaX C500

[HeyGen-6](https://huggingface.co/lucataco/hunyuan-musubi-lora-heygen-6)
is a rank-32 Musubi LoRA for [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo).
The [A100 loader](../../../models/hunyuan_musubi_heygen_6/infer.py) fuses it
into 320 linear layers at scale 1/32. C500 uses PyTorch attention and keeps
the BF16 transformer, FP16 text encoders and FP16 VAE. Each clip uses 30
steps, flow shift 7 and embedded guidance 6 with CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Follow the
[one-time lookup table export](../pyramid_flow_sd3/README.md#inference)
to place `a100-trig.npz` in `outputs/`. The launcher downloads the base model,
[FastHunyuan text encoders](https://huggingface.co/FastVideo/FastHunyuan)
and adapter from Hugging Face.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/hunyuan_musubi_heygen_6/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [VBench](../../../../evaluation/vbench_t2v/README.md)
generates 15 clips with seeds 42–56. Each clip contains 33 frames at
512 × 320 and 24 fps. The CPU scorer averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_musubi_heygen_6
```
