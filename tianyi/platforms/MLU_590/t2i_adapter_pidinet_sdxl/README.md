# SDXL T2I-Adapter PiDiNet on MLU590

[PiDiNet](https://huggingface.co/lllyasviel/Annotators) extracts edges from a
reference photo. The [sketch adapter](https://huggingface.co/TencentARC/t2i-adapter-sketch-sdxl-1.0)
uses those edges to guide [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).
The launcher downloads all three checkpoints from Hugging Face.

## Inference

SDXL runs in FP16 at 1024 × 1024
with 20 steps, guidance 5 and adapter strength 0.8.

Example input · [bench.jpg](../../../models/t2i_adapter_pidinet_sdxl/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/t2i_adapter_pidinet_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_pidinet_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval downloads [100 COCO val2014 crops](../../../../evaluation/geneval/coco_val2014_553.jsonl) and extracts
one edge map per prompt on MLU590. The seeds run from 42 to 141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model t2i_adapter_pidinet_sdxl
```

Add `--full` to evaluate all 553 prompts.
