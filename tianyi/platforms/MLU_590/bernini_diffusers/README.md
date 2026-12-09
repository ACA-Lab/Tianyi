# Bernini-Diffusers

Bernini generates an image from a text prompt. The single-device launcher uses the public [Bernini-Diffusers checkpoint][weights] with the author's guidance mode, 50 UniPC steps and 512 × 512 output.

```bash
tianyi/platforms/MLU_590/bernini_diffusers/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/) generates one image for each of the first 100 prompts and runs the CPU evaluator in the shared image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bernini_diffusers
```

[weights]: https://huggingface.co/ByteDance/Bernini-Diffusers/tree/b988d6af97714041e0d21a31d4faff5ac42bac09
