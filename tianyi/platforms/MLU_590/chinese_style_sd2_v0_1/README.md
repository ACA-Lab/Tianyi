# Midu Chinese Style SD2 v0.1 on MLU590

Midu's Stable Diffusion 2 checkpoint generates Chinese-style illustrations.

~~~sh
tianyi/platforms/MLU_590/chinese_style_sd2_v0_1/run.sh \
  --prompt "an ink painting of mountains" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model chinese_style_sd2_v0_1
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
