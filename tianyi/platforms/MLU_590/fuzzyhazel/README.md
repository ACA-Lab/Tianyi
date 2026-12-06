# FuzzyHazel on MLU590

FuzzyHazel generates images with a two-stage ComfyUI workflow.

~~~sh
tianyi/platforms/MLU_590/fuzzyhazel/run.sh \
  --prompt "a photograph of a bicycle" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model fuzzyhazel
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
