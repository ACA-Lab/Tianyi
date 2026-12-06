# ControlNet 1.1 MLSD on MLU590

This Stable Diffusion ControlNet conditions generation on straight-line segments extracted by MLSD.

~~~sh
tianyi/platforms/MLU_590/controlnet_sd15_mlsd_coco25/run.sh \
  --image /outputs/reference.jpg --prompt "a photograph of the scene" --seed 42 \
  --output /outputs/sample.png
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_mlsd_coco25
~~~

The evaluation compares conditioning on the fixed 25-image COCO subset.

Place the RGB reference at `outputs/reference.jpg`.
