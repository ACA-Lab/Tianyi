# SDXL VAE FP16 Fix on MLU590

This SDXL autoencoder reconstructs images in FP16.

~~~sh
tianyi/platforms/MLU_590/sdxl_vae_fp16_fix/run.sh \
  --image /outputs/input.png --output /outputs/reconstruction.png
python3 evaluation/div2k_vae/evaluate_MLU590.py --model sdxl_vae_fp16_fix
~~~

The evaluator measures reconstruction quality on DIV2K.

Place the input at `outputs/input.png`.
