# FLUX Animation2K on MLU590

Animation2K is a FLUX.1-dev LoRA for animation-style still images.

~~~sh
tianyi/platforms/MLU_590/nerijs_flux_animation2k/run.sh \
  --prompt "An animated illustration of a bicycle on a seaside road" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model nerijs_flux_animation2k
~~~

The MLU GenEval recipe generates 1024 × 1024 images in 28 steps. Scores are saved under `outputs/nerijs_flux_animation2k/geneval100-mlu590/`.
