# DreamShaper 8 ComfyUI on MetaX C500

DreamShaper 8 generates images from text. The shared ComfyUI workflow
uses CLIP skip 2 and samples at 512 × 768 with 30 DPM++ 2M steps on the
Karras schedule, guidance 7 and a CPU seed. Both platforms use FP16
denoising and text encoding and a BF16 VAE.
[Model weights](https://huggingface.co/Lykon/DreamShaper/tree/228d79cb20811466f5c5710aa91f05dabd0b8a14)

Run from the repository root with the shared C500 image. The first run
downloads the pinned checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_8_comfy/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.84375 on A100 and 0.81875 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_8_comfy
```
