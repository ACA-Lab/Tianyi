# QuantStack FLUX.2 Klein 9B KV GGUF on MLU590

This FLUX.2 Klein checkpoint edits an RGB source image from a text instruction. It uses Q6_K weights with the CPU KV cache node from the published workflow. The workflow resizes the reference to one megapixel with Lanczos and generates a 1024 × 1024 image with four Euler steps, CFG 1, and CPU-seeded noise.

The launcher downloads the pinned [GGUF checkpoint](https://huggingface.co/QuantStack/FLUX.2-Klein-9B-KV-GGUF/tree/f4b7b4b0750b7b5cd112f9cc6e386a2ded10061f) and the [Qwen text encoder and VAE](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f).

Example input · [castle.jpg](../../../models/quantstack_klein_9b_kv_gguf/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/quantstack_klein_9b_kv_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_klein_9b_kv_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model quantstack_klein_9b_kv_gguf
```

Evaluation runs the 50 ImgEdit cases and writes the Judge results under `outputs/quantstack_klein_9b_kv_gguf/imgedit50-mlu590/`.
