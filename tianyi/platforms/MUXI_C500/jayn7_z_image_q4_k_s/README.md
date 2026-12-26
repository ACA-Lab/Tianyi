# Z-Image Q4_K_S on MetaX C500

Z-Image Q4_K_S generates images from text with a quantized Z-Image transformer. C500 and A100 use the same ComfyUI workflow, Qwen3-4B encoder, VAE, and CPU-generated initial noise. The workflow produces 1024 × 1024 images in 25 res_multistep steps with the simple schedule, shift 3, and CFG 4. [Transformer](https://huggingface.co/jayn7/Z-Image-GGUF/tree/a40d12f9689f5eabfccde9a84cfd51fce584dd5f) · [Encoder and VAE](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the three pinned weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/jayn7_z_image_q4_k_s/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The C500 evaluator uses the same 100 captions and seeds as A100. The archived C500 score was **0.89375**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jayn7_z_image_q4_k_s
```
