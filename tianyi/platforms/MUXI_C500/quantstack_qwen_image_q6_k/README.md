# QuantStack Qwen-Image Q6_K on MetaX C500

This Qwen-Image release uses a Q6_K GGUF denoiser for text-to-image generation. C500 runs the A100 workflow at 1024 × 1024 with 50 Euler steps, the simple schedule, shift 3.1 and CFG 4. The first run downloads the pinned [GGUF checkpoint](https://huggingface.co/QuantStack/Qwen-Image-GGUF/tree/257f261fa92593bed760aa6fa3f7921a49fea00f), the scaled FP8 text encoder and the VAE from the [ComfyUI release](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/quantstack_qwen_image_q6_k/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_qwen_image_q6_k
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. Both accepted runs scored **0.99375**.
