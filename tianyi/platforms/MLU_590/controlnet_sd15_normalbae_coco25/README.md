# ControlNet 1.1 NormalBae on MLU590

This Stable Diffusion ControlNet conditions generation on surface normals estimated by NormalBae.

~~~sh
tianyi/platforms/MLU_590/controlnet_sd15_normalbae_coco25/run.sh \
  --image /outputs/reference.jpg --prompt "a photograph of the scene" --seed 42 \
  --output /outputs/sample.png
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_normalbae_coco25
~~~

The evaluation compares conditioning on the fixed 25-image COCO subset.

Place the RGB reference at `outputs/reference.jpg`.
