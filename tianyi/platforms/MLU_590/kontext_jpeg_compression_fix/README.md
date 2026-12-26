# Kontext JPEG Compression Fix on MLU590

[This LoRA](https://huggingface.co/fofr/flux-kontext-dev-jpeg-compression-fix-lora)
uses [FLUX.1 Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
to reduce JPEG artifacts. It passes the original RGB image to the pipeline
and adds `fix the jpeg compression` to the prompt. Output is 512 × 512 with
20 Euler steps and guidance 3.5.

## Inference

Accept the base model terms on Hugging Face and set `HF_TOKEN` for the
[MLU590 image](../../../../dockerfiles/README.md). The launcher downloads
the base model and LoRA. For a new cache, run
`python3 -m scripts.build_mlu590_sincos` once on an A100 and copy
`$HF_HOME/tianyi/a100-sincos` to the MLU cache for matching initial noise.

Example input · [castle.jpg](../../../models/kontext_jpeg_compression_fix/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/kontext_jpeg_compression_fix/run.sh \
  --image /workspace/tianyi/models/kontext_jpeg_compression_fix/castle.jpg \
  --prompt 'Recover fine details in the brickwork.' \
  --seed 42 --output /outputs/restored.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds
42–91. The MLU judge uses the original instructions without the trigger phrase.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model kontext_jpeg_compression_fix
```
