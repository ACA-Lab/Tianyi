# MeinaMix v11 on MLU590

MeinaMix v11 is a Stable Diffusion checkpoint for anime-style images.

~~~sh
tianyi/platforms/MLU_590/meina_mix_v11/run.sh \
  --prompt "an anime illustration of a person reading" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model meina_mix_v11
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
