# MistoLine SDXL on MLU590

[MistoLine](https://huggingface.co/TheMistoAI/MistoLine/tree/1d9d0b3d48b295cf70d80a0f839a3055672f8393) uses Canny edges from a reference photo to control SDXL generation. The launcher downloads the pinned ControlNet from Hugging Face and the SDXL base from ModelScope. It retains the photo's aspect ratio, resizes the short edge to 768 and uses 20 FP16 inference steps with guidance 6.5 and ControlNet strength 0.8.

## Inference

Example input · [bench.jpg](../../../models/mistoline_sdxl/bench.jpg)

```bash
tianyi/platforms/MLU_590/mistoline_sdxl/run.sh \
  --image /workspace/tianyi/models/mistoline_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mistoline_sdxl
```

The scorer checks the prompt against images generated from 100 fixed COCO references. The archived scores were 0.66875 on A100 and 0.66250 on MLU590.
