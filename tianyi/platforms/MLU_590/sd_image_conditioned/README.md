# Stable Diffusion Image Conditioned on MLU590

Generate an image variation with Lambda’s FP32 checkpoint and original PLMS sampler. The release uses 25 steps, guidance 3 and 512 × 512 output. PLMS keeps its FP64 schedule coefficients on the CPU. Model inference uses MLU590. [Model weights](https://huggingface.co/lambda/stable-diffusion-image-conditioned/tree/c24656f0a8ef81625d4fc4ec097dd97971139ad9)

Example input · [castle.jpg](../../../models/sd_image_conditioned/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd_image_conditioned/run.sh \
  --image /workspace/tianyi/models/sd_image_conditioned/castle.jpg --seed 42 \
  --output /outputs/variation.png
```

The evaluator reports CLIP similarity, FID and KID for 100 ImageNetV2 reference–variation pairs.

```sh
python3 evaluation/imagenetv2_image_conditioned/evaluate_MLU590.py --model sd_image_conditioned
```
