# QuantStack Qwen-Image-Distill Q6_K on MetaX C500

QuantStack's Q6_K GGUF checkpoint generates images from text with the scaled FP8 Qwen 2.5 VL 7B text encoder and the Qwen-Image VAE. The A100 and C500 workflow generates 1024 × 1024 images with 15 Euler steps, the simple schedule, CFG 1, shift 3.1 and an empty negative prompt. [GGUF checkpoint](https://huggingface.co/QuantStack/Qwen-Image-Distill-GGUF/tree/775cf6720f00e179754364952b1015ccc85c2927) · [Text encoder and VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/quantstack_qwen_image_distill_q6_k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) scores single-object and two-object accuracy using the same 100 prompts and seeds as A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_qwen_image_distill_q6_k
```
