# MagicalMix v2 on MLU590

MagicalMix v2 is a Stable Diffusion checkpoint for stylized text-to-image generation.

~~~sh
tianyi/platforms/MLU_590/magical_mix_v2/run.sh \
  --prompt "a painterly portrait of a traveler" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model magical_mix_v2
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
