# Knollingcase SD 2.0 Embedding on MetaX C500

Knollingcase adds a learned token to Stable Diffusion 2.0 for images of objects arranged in a grid or display case. The runner downloads the base and the v4 embedding on first use.

Both platforms use FP16 text encoding and denoising, FP32 VAE decoding, 50 DDIM steps, CFG 7.5, and CPU seeds for 512 × 512 images. The C500 launcher disables FlashAttention to preserve the CLIP causal mask.

[Stable Diffusion 2.0 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2/files?Revision=10c1b4bed6a95ccc82f3710e71e072b1bdf54643) · [Knollingcase embedding](https://huggingface.co/ProGamerGov/knollingcase-embeddings-sd-v2-0/tree/12b0372a2bf03ce4388b5544cc3555b0f974781b)

## Inference

Build the shared image, set `MUXI_RENDER_DEVICE` to the allocated C500 render node, and include `kc16` in the prompt to activate the style. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/knollingcase_sd2_embedding/run.sh \
  --prompt "a model train in a transparent display case, kc16" \
  --seed 42 --output /outputs/knollingcase-sd2.png
```

## Evaluation

The evaluator passes the 100 GenEval prompts unchanged. This measures object presence and counts on the original benchmark prompts. C500 scored **0.53750** and A100 scored **0.55000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model knollingcase_sd2_embedding
```
