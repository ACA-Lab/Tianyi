# Unsloth Z-Image Q8_0 on MetaX C500

Unsloth Z-Image Q8_0 generates images from text using the quantized Z-Image
transformer. The shared C500 image downloads the Q8_0 GGUF, Qwen 3 text
encoder and VAE from Hugging Face. The workflow uses BF16 denoising, an
FP32 VAE, 50 Euler steps, the simple schedule and CFG 4 at 1024 × 1024.
[Model weights](https://huggingface.co/unsloth/Z-Image-GGUF/tree/a84a5f4e7dcff6bc446c0a54a477a4a21aa800b0)

```sh
bash tianyi/platforms/MUXI_C500/unsloth_z_image_q8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/) uses the frozen
100 prompts and reports single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unsloth_z_image_q8
```
