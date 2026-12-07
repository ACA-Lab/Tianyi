# Realistic Vision V5.1 on MetaX C500

Realistic Vision V5.1 is a Stable Diffusion checkpoint for photorealistic images. C500 and A100 use the same FP16 Diffusers components, including the VAE in the pinned revision. Both generate 512 × 512 images with 30 Euler Ancestral steps, guidance 5.0, the negative prompt from the shared configuration, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Realistic Vision V5.1 weights](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v5_1_novae/run.sh \
  --prompt 'a photograph of a small bookstore on an autumn afternoon' --seed 42 --output /outputs/bookstore.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.75000** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v5_1_novae
```
