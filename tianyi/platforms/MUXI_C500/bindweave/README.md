# BindWeave 14B on MetaX C500

[BindWeave](https://huggingface.co/ByteDance/BindWeave) generates a video from
a reference image and a description of the motion. It uses
[Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) to encode the
image and prompt together before sampling with Wan2.1.

## Inference

Follow the [single-card setup](../README.md#setup). The first run downloads the
[FP16 checkpoint](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Bindweave/Wan2_1-I2V-14B-Bindweave_fp16.safetensors)
and Qwen weights from Hugging Face, and the Wan encoders and VAE from ModelScope.

Example input · [kitchen-00.jpg](../../../models/bindweave/kitchen-00.jpg)

```bash
bash tianyi/platforms/MUXI_C500/bindweave/run.sh \
  --image /workspace/tianyi/models/bindweave/kitchen-00.jpg \
  --prompt 'A yellow toy bulldozer rolls forward' \
  --seed 42 --output /outputs/video.mp4
```

The shared A100 workflow generates 81 frames at 832 × 480 and 16 fps using
50 UniPC steps, CFG 5 and shift 5. It offloads 20 blocks to the CPU and runs
Qwen and the VAE in BF16. On C500, long image sequences use blocks of 512
queries, each attending to all keys allowed by the original mask.

## Evaluation

Run the [VBench I2V benchmark](../../../../evaluation/vbench_i2v/README.md)
to generate and score all 15 reference clips.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model bindweave
```
