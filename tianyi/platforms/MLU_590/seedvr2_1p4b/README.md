# SeedVR2 1.4B on MLU590

SeedVR2 1.4B restores and upscales a still image by 4×.

~~~sh
tianyi/platforms/MLU_590/seedvr2_1p4b/run.sh \
  --image /outputs/input.png --output /outputs/upscaled.png --seed 42
python3 evaluation/nasa_iss075_sr/evaluate_MLU590.py --model seedvr2_1p4b
~~~

The evaluation reports PSNR and SSIM on ten paired NASA ISS075 crops.

Place the input at `outputs/input.png`.
