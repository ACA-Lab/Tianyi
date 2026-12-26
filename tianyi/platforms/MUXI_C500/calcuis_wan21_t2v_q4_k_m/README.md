# Calcuis Wan2.1 T2V 14B Q4_K_M on MetaX C500

Wan2.1 generates an 81-frame video at 832 × 480 and 16 fps from a text prompt.
The [A100 workflow](../../../models/calcuis_wan21_t2v_q4_k_m/workflow.json)
uses 50 UniPC steps with the simple schedule, CFG 5 and shift 5. ComfyUI runs
the FP16 text encoder on CPU and decodes the video in BF16 on C500.

## Inference

[Build the shared image and select one GPU](../README.md#setup).
The first run downloads the [Q4_K_M transformer and UMT5 encoder](https://huggingface.co/calcuis/wan-gguf)
and the [FP32 VAE checkpoint](https://huggingface.co/Kijai/WanVideo_comfy/blob/b4fde5290d401dff216d70a915643411e9532951/Wan2_1_VAE_fp32.safetensors).

```sh
bash tianyi/platforms/MUXI_C500/calcuis_wan21_t2v_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The [VBench diagnostic](../../../../evaluation/vbench_t2v/README.md) uses the
same 15 prompts and seeds 42–56 as A100. Both platforms generate 81 frames
per video. The formal protocol requires 125 frames.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_wan21_t2v_q4_k_m
```
