# Wan2.1 T2V 1.3B F16 GGUF on MetaX C500

Wan2.1 generates a video from a text prompt. It uses the
[F16 GGUF transformer](https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF/blob/5a512b15fc35d1b67a074cfe55a591be9e9ef9b5/Wan2.1-T2V-1.3B-F16.gguf)
with the BF16 text encoder and FP32 VAE from
[Wan-AI](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b).
The [shared A100 settings](../../../models/wan21_t2v_1_3b_f16_gguf/config.json)
use 50 UniPC steps and guidance 5. Each clip has 81 frames at 832 × 480 and 16 fps.

## Inference

Set `MUXI_RENDER_DEVICE` to the assigned render node. The shared C500 image
downloads the checkpoints from Hugging Face on the first run.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/wan21_t2v_1_3b_f16_gguf/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21-f16.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates clips for
the 15 original prompts and evaluates all 16 dimensions on CPU. The mean was **0.701846** on C500 and **0.722432** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_1_3b_f16_gguf
```
