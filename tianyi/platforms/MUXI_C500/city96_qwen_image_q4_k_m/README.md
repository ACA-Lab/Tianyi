# City96 Qwen-Image Q4_K_M on MetaX C500

City96's Q4_K_M release is a quantized Qwen-Image model for text-to-image generation. C500 runs the same ComfyUI workflow as A100 with BF16 sampling, 20 Euler steps, the normal schedule and CFG 4.5 at 1280 × 768. The first run downloads the pinned [GGUF checkpoint](https://huggingface.co/city96/Qwen-Image-gguf/tree/e77babc55af111419e1714a7a0a848b9cac25db7), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) and [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/city96_qwen_image_q4_k_m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model city96_qwen_image_q4_k_m
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. Both accepted runs scored **1.000**.
