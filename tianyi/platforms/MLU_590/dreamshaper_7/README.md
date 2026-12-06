# DreamShaper 7 on MLU590

DreamShaper 7 is a Stable Diffusion checkpoint for illustration and photorealistic generation.

~~~sh
tianyi/platforms/MLU_590/dreamshaper_7/run.sh \
  --prompt "an illustrated forest path" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_7
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
