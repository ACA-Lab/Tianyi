# Meissonic on MLU590

Meissonic generates images from text by predicting discrete image tokens.

~~~sh
tianyi/platforms/MLU_590/meissonic/run.sh \
  --prompt "a green mug on a kitchen table" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model meissonic
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
