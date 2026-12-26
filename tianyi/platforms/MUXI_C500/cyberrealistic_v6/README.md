# CyberRealistic V6 on MetaX C500

CyberRealistic V6 is a Stable Diffusion checkpoint for photorealistic text-to-image generation. The C500 and A100 runners share the same FP16 U-Net, VAE and external CLIP text encoder, using 512 × 512 pixels, 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [CyberRealistic weights](https://huggingface.co/cyberdelia/CyberRealistic/tree/99827f96edd717dacb28c68560680c201c55df05)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card. The inference entry point downloads the checkpoint and CLIP weights into the Hugging Face cache. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/cyberrealistic_v6/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The C500 runner scored **0.85** on all 100 GenEval prompts. Scoring the archived A100 images with the same evaluator also gave **0.85**. Both batches passed 80 of 80 single-object prompts and 14 of 20 two-object prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_v6
```
