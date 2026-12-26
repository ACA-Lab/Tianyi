# Realistic Vision v1.4 on MetaX C500

Realistic Vision v1.4 is a Stable Diffusion checkpoint for photorealistic images. C500 and A100 use the same FP16 components and generate 512 × 512 images with 20 PNDM steps, guidance 7.5, and a seeded GPU generator. The C500 launcher enables the A100-compatible initial noise used in acceptance.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Realistic Vision v1.4 weights](https://huggingface.co/SG161222/Realistic_Vision_V1.4/tree/9c62387d150ddc51db7a0992b1de386fd7151fa7)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v1_4/run.sh \
  --prompt 'a photograph of an old camera sitting on a wooden table' --seed 42 --output /outputs/camera.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.61250** on C500 and **0.62500** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v1_4
```
