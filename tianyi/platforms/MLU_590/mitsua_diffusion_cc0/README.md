# Mitsua Diffusion CC0 on MLU590

Mitsua Diffusion CC0 is a Stable Diffusion text-to-image checkpoint released by Mitsua.

~~~sh
tianyi/platforms/MLU_590/mitsua_diffusion_cc0/run.sh \
  --prompt "a drawing of a blue bird" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model mitsua_diffusion_cc0
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
