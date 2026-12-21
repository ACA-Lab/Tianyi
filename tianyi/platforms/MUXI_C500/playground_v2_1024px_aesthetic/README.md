# Playground v2 on MetaX C500

Playground v2 is an SDXL-based text-to-image model trained for 1024 × 1024 output. C500 reuses the A100 loader with the published FP16 variant and FP32 VAE decoding. The GenEval configuration uses 512 × 512 output, 50 Euler Ancestral steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator on both platforms. [Published checkpoint](https://huggingface.co/playgroundai/playground-v2-1024px-aesthetic/tree/737a24ebe3ae4e5421110879168be188853d86c8)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/playground_v2_1024px_aesthetic/run.sh \
  --prompt 'a blue bicycle leaning against a brick wall' \
  --seed 42 --output /outputs/bicycle.png
```

## Evaluation

Keep the C500 available for both image generation and GenEval scoring.

Mean category accuracy was **0.38125** on both C500 and A100 over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model playground_v2_1024px_aesthetic
```
