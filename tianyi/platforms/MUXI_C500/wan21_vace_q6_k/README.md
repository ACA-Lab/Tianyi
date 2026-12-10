# Wan2.1 VACE 14B Q6_K on MetaX C500

Wan2.1 VACE generates a video from a text prompt. This workflow combines the
QuantStack Q6_K checkpoint with the CausVid LoRA at strength 0.7. It uses four
UniPC steps, guidance 1, and FP16 sampling, then decodes with the BF16 Wan VAE.
ComfyUI writes an MP4 with 81 frames at 1280 × 720 and 16 fps.
[QuantStack checkpoint](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/tree/18432c8dcafd3170bc92ba933510b3bad440f3fe)
· [CausVid LoRA](https://huggingface.co/Kijai/WanVideo_comfy/tree/8260d429d19fd7a72304cad059160b95d843913f)

Build the shared C500 image from the repository root. The launcher downloads
the pinned model weights and uses the same workflow as A100.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/wan21_vace_q6_k/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21-vace.mp4
```

The evaluation runs the same 15 prompts and seeds as A100 and averages the
16 VBench dimensions. [VBench setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_vace_q6_k
```
