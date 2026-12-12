# Unsloth Qwen-Image-2512 Q4_K_M on MetaX C500

[Unsloth’s Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/tree/1626d7531f84b4d2ea1cd6d2e69f41ec027dd354)
generates images from text with Qwen-Image-2512. The [A100 workflow](../../../models/unsloth_qwen_image_2512_q4_k_m/workflow.json)
uses 50 Euler steps with the simple schedule, shift 3.1 and CFG 4 at
1664 × 928. The denoiser and VAE run in BF16.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and select the render node assigned to your card.
The first run downloads the GGUF weights and the
[Qwen-Image text encoder and VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)
from Hugging Face. The scaled FP8 encoder runs in FP16.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/unsloth_qwen_image_2512_q4_k_m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The image is saved to `outputs/bench.png`.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#unsloth-qwen-image-2512-q4_k_m-on-c500)
uses the first 100 prompts with seeds 42–141. Both platforms scored
**0.95** for this quantization.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unsloth_qwen_image_2512_q4_k_m
```
