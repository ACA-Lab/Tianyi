# UNO on MLU590

UNO uses a [rank-512 adapter](https://huggingface.co/bytedance-research/UNO/tree/cd4a5a8896243db22aaf4a2d3d2a9511c437fb12) to generate an image from a prompt and a reference photo. The reference is resized to 512 pixels on its long side. Both platforms use [the same settings](../../../models/uno/config.json) for FLUX.1-dev. The MLU generates 512 × 512 images in 25 steps with guidance 4.

## Inference

Run from the repository root with the shared MLU590 image. The launcher fetches weights from Hugging Face and ModelScope. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [bench.jpg](../../../models/uno/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/uno/run.sh \
  --image /workspace/tianyi/models/uno/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/uno.png
```

## GenEval

Each prompt uses a class-matched COCO val2014 reference. The evaluator builds seven two-object references from pairs of crops using the [reference mapping](../../../../evaluation/geneval/uno_coco_references.jsonl). The [GenEval run](../../../../evaluation/geneval/README.md) used the CPU detector and scored **0.76875** on MLU590 and **0.74375** on the approved A100 rerun. The VAE samples from the device’s default random stream, so a repeat run can produce different images.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model uno
```
