# ControlNet 1.1 InstructPix2Pix on MLU590

This Stable Diffusion ControlNet edits a reference image from a text instruction.

~~~sh
tianyi/platforms/MLU_590/controlnet_sd15_instructpix2pix/run.sh \
  --image /outputs/input.jpg --prompt "Make the sky cloudy" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_sd15_instructpix2pix
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
