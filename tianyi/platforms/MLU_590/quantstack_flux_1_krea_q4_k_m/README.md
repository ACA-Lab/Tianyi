# FLUX.1 Krea Q4_K_M on MLU590

This is QuantStack's GGUF quantization of FLUX.1 Krea, a text-to-image model for photographic images. It runs the same ComfyUI graph as the A100 implementation, with 28 Euler steps and FLUX guidance 3.5 at 1024 × 1024. The first run fetches the GGUF, CLIP-L and T5-XXL from Hugging Face and the FLUX VAE from ModelScope. [Quantized weights](https://huggingface.co/QuantStack/FLUX.1-Krea-dev-GGUF/tree/b17b5df266ee23dcdea70e027173002aac36a1c8) · [VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev)

## Inference

Run from the repository root with the shared MLU590 image. The default output mount writes the result to `outputs/quantstack_flux_1_krea_q4_k_m/sample.png`.

```sh
bash tianyi/platforms/MLU_590/quantstack_flux_1_krea_q4_k_m/run.sh \
  --prompt 'a photograph of a ferry pulling into a foggy harbor' \
  --seed 42 --output /outputs/quantstack_flux_1_krea_q4_k_m/sample.png
```

## Evaluation

GenEval runs the first 100 published prompts with seeds 42 through 141. The same Docker image runs inference on MLU590 and scoring on CPU. The archived MLU590 score was **0.95000**, with 80/80 single-object and 18/20 two-object prompts correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model quantstack_flux_1_krea_q4_k_m
```

Images and `geneval_metrics.json` are saved under `outputs/quantstack_flux_1_krea_q4_k_m/geneval100-mlu590/`.
