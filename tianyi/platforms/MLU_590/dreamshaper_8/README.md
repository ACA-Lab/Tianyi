# DreamShaper 8 on MLU590

DreamShaper 8 is a Stable Diffusion checkpoint for text-to-image generation.

~~~sh
tianyi/platforms/MLU_590/dreamshaper_8/run.sh \
  --prompt "an oil painting of a fishing boat" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_8
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
