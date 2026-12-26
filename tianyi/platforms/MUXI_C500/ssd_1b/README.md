# SSD-1B on MetaX C500

SSD-1B is a distilled SDXL model for text-to-image generation. The C500 launcher uses the A100 pipeline, including the CLIP position IDs stored in the published FP16 checkpoint. Both platforms use 1024 × 1024 images, 50 Euler steps, guidance 9, and the same negative prompt. C500 uses MACA's A100-compatible CUDA generator. [Published checkpoint](https://huggingface.co/segmind/SSD-1B/tree/60987f37e94cd59c36b1cba832b9f97b57395a10) · [Sampling parameters](../../../models/ssd_1b/config.json)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ssd_1b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Mean category accuracy was **0.81875** on both C500 and A100 over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ssd_1b
```
