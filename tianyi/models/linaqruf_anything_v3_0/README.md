# Anything v3.0 (Linaqruf)

The archived Linaqruf release used Anything-V3.0-pruned-fp16.safetensors (SHA-256 `ed376204fb1e93cde85757de92c9f737dfb53cef97e7fadb33b99f94e2423469`). The public mirror below holds this exact checkpoint. The A100 run loaded it with the Stable Diffusion v1 configuration and a separate CLIP encoder and tokenizer. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a CUDA generator. [Checksum-matched public mirror](https://huggingface.co/admruul/anything-v3.0/tree/6ee5f26c14519bfe3d75e42694ed9e777b7ad7e1) · [Linaqruf model page](https://huggingface.co/Linaqruf/anything-v3.0) · [Generation settings](config.json)

```bash
bash tianyi/models/linaqruf_anything_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/linaqruf_anything_v3_0/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 75 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model linaqruf_anything_v3_0
```
