# ControlNet 1.1 Inpaint on MLU590

This Stable Diffusion 1.5 ControlNet regenerates image content using an inpainting condition.

~~~sh
tianyi/platforms/MLU_590/controlnet_sd15_inpaint/run.sh \
  --image /outputs/input.jpg --prompt "Turn it into a watercolor" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_sd15_inpaint
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
