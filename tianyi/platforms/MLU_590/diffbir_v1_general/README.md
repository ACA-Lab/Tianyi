# DiffBIR v1 General on MLU590

DiffBIR restores degraded images with a diffusion model conditioned on the input.

~~~sh
tianyi/platforms/MLU_590/diffbir_v1_general/run.sh \
  --image /outputs/input.png --output /outputs/restored.png --seed 42
python3 evaluation/commons_portraits/evaluate_MLU590.py --model diffbir_v1_general
~~~

The paired restoration evaluation uses the fixed Commons portraits.

Place the image at `outputs/input.png`.
