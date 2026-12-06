# NeverEnding Dream 1.22 on MLU590

NeverEnding Dream 1.22 is a Stable Diffusion checkpoint for rendered and photographic styles.

~~~sh
tianyi/platforms/MLU_590/never_ending_dream_1_22/run.sh \
  --prompt "a portrait taken at sunset" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model never_ending_dream_1_22
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
