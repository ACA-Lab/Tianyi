# Z-Image-Turbo DeJPEG Detailed on Ascend 910B

Use the [DeJPEG Detailed LoRA](https://huggingface.co/wcde/Z-Image-Turbo-DeJPEG-Lora) at scale 1 with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). The default is 8 steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/z_image_turbo_dejpeg/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.95**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_dejpeg
```
