# Color-Canny ControlNet

The archived A100 run used matched COCO val2014 photos for all 100 GenEval prompts. Seven two-object prompts used a composite of two cropped objects. Each RGB reference was resized directly to 512 × 512 and pixels on Canny edges were painted dark gray while the other pixels retained their original colors. The SD1.5 pipeline used FP16, 25 UniPC steps, guidance scale 7 and ControlNet scale 0.8. The score measures prompt agreement with this color condition. COCO overlap with training data is unknown. [Model release](https://huggingface.co/ghoskno/Color-Canny-Controlnet-model/tree/743370599a342b08747e4ed77285ca03719a95e4) · [Generation settings](config.json)

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/color_canny_controlnet/run.sh --image /workspace/tianyi/models/color_canny_controlnet/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/color_canny_controlnet/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6875**, with 74 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model color_canny_controlnet
```
