# Realistic Vision v1.3 on MetaX C500

Realistic Vision v1.3 is a Stable Diffusion model for generating photorealistic images from text. The runner downloads the pinned Diffusers checkpoint on first use. It generates 512 × 512 images in FP16 with 25 PNDM steps, CFG 7.5, and a CUDA seed on the allocated card. [Realistic Vision v1.3 weights](https://huggingface.co/SG161222/Realistic_Vision_V1.3/tree/ccab6f93ea53608f383a3c6728d73ba3e86e8c99)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v1_3/run.sh \
  --prompt "Photo of a green bicycle leaning against a brick wall" \
  --seed 42 --output /outputs/realistic-vision-v1-3.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.74375** and A100 scored **0.73750**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v1_3
```
