# DreamShaper XL Lightning on MLU590

DreamShaper XL Lightning is a distilled SDXL checkpoint for few-step image generation.

~~~sh
tianyi/platforms/MLU_590/dreamshaper_xl_lightning/run.sh \
  --prompt "a painted wooden toy" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_xl_lightning
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
