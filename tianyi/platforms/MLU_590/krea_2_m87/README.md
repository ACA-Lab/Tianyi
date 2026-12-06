# Krea 2 M87 on MLU590

This adapter applies M87 to Krea 2 for text-to-image generation.

~~~sh
tianyi/platforms/MLU_590/krea_2_m87/run.sh \
  --prompt "a glass vase on a tabletop" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_m87
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
