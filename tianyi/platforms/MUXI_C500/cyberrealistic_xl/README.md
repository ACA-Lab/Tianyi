# CyberRealistic XL on MetaX C500

CyberRealistic XL is an SDXL checkpoint for photorealistic text-to-image generation. C500 reuses the A100 inference code and the same FP16 checkpoint with 512 × 512 images, 20 Euler steps, and guidance 7. The runner downloads the pinned checkpoint and SDXL model configuration on first use. [CyberRealistic XL weights](https://huggingface.co/cyberdelia/CyberRealisticXL/tree/c04ae13b465d19763561a834d625a3d504a4f315)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/cyberrealistic_xl/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/cyberrealistic.png
```

## Evaluation

C500 and A100 both scored **0.86875** on the 100-prompt GenEval run. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_xl
```
