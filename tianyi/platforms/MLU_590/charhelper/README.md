# CharHelper on MLU590

CharHelper generates images from text with a Stable Diffusion pipeline.

~~~sh
tianyi/platforms/MLU_590/charhelper/run.sh \
  --prompt "a traveler wearing a blue coat" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model charhelper
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
