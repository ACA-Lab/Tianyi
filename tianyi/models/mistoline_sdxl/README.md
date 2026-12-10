# MistoLine SDXL

MistoLine conditions SDXL on white Canny edges extracted from a reference photo. The archived run uses FP16 with model CPU offload on one A100, 20 denoising steps, CFG 6.5 and ControlNet strength 0.8. Images retain the aspect ratio of the reference with a short edge of 768 pixels, rounded to multiples of eight. [ControlNet](https://huggingface.co/TheMistoAI/MistoLine/tree/1d9d0b3d48b295cf70d80a0f839a3055672f8393) · [Sampling settings](config.json)

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/mistoline_sdxl/run.sh --image /workspace/tianyi/models/mistoline_sdxl/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/mistoline.png
python3 evaluation/geneval/evaluate.py --model mistoline_sdxl
```

The archived conditional GenEval100 score is **0.66875**. The evaluation downloads the frozen COCO val2014 references and rebuilds the seven two-photo composites before extracting edges. [Evaluation](../../../evaluation/geneval/README.md)
