# ControlNet 1.1 Canny on MLU590

This Stable Diffusion ControlNet conditions generation on Canny edges extracted from a reference.

~~~sh
tianyi/platforms/MLU_590/controlnet_v11p_sd15_canny/run.sh \
  --image /outputs/reference.jpg --prompt "a photograph of the scene" --seed 42 \
  --output /outputs/sample.png
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_v11p_sd15_canny
~~~

The evaluation compares conditioning on the fixed 25-image COCO subset.

Place the RGB reference at `outputs/reference.jpg`.
