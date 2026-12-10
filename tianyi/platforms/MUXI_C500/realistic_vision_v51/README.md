# Realistic Vision v5.1 on MetaX C500

Realistic Vision v5.1 is a Stable Diffusion checkpoint for photorealistic
images. C500 uses the A100 loader and the same FP16 weights. Both platforms
use 512 × 512 images, 50 PNDM steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/stablediffusionapi/realistic-vision-v51/tree/19e3643d7d963c156d01537188ec08f0b79a514a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v51/run.sh \
  --prompt 'a photograph of a quiet street at sunrise' --seed 42 \
  --output /outputs/realistic_vision_v51/street.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.82500** and A100 scored **0.80000**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v51
```
