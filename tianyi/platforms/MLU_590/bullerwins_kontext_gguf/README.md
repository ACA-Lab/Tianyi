# Bullerwins FLUX.1 Kontext Q4_K_M on MLU590

[Bullerwins](https://huggingface.co/bullerwins/FLUX.1-Kontext-dev-GGUF)
provides a quantized FLUX.1 Kontext model for instruction-based image editing.
The [ComfyUI workflow](../../../models/bullerwins_kontext_gguf/workflow.json)
uses 28 Euler steps, the simple schedule, guidance 2.5 and CFG 1.
The MLU adds the bias after the BF16 matrix product.

## Inference

Accept the [VAE license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
and set `HF_TOKEN`. The first run downloads the GGUF, CLIP-L, T5 and VAE
from Hugging Face.

Example input · [castle.jpg](../../../models/bullerwins_kontext_gguf/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/bullerwins_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/bullerwins_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## ImgEdit

[ImgEdit](../../../../evaluation/imgedit/README.md) runs the 50 benchmark
instructions with seeds 42–91. The judge scores each edit on the MLU.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model bullerwins_kontext_gguf
```
