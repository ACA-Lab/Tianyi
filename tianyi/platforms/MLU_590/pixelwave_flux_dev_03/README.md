# PixelWave FLUX.1-dev 03 on MLU590

PixelWave 03 is a FLUX.1-dev text-to-image fine-tune. This MLU recipe uses FP16 and 28 sampling steps.

~~~sh
tianyi/platforms/MLU_590/pixelwave_flux_dev_03/run.sh \
  --prompt "a photograph of a red bicycle by a wall" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model pixelwave_flux_dev_03
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
