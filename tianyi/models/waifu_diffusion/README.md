# Waifu Diffusion

Run a prompt on one A100.

```sh
bash tianyi/models/waifu_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu_diffusion/bench.png
```

Inference loads the four published FP16 weight files, including the original safety checker, and uses the PNDM scheduler. The archived protocol used 30 steps, guidance 7.0, a CUDA random generator and 512 × 512 output. [Published model](https://huggingface.co/hakurei/waifu-diffusion/tree/87a6d830b9b23f7e5727f162782cf3f4a7a84be1) · [Parameters and negative prompt](config.json)

Run the 100-prompt GenEval benchmark.

```sh
python3 evaluation/geneval/evaluate.py --model waifu_diffusion
```

The original checker returned black images for 11 prompts. All 100 returned images were included in the archived score. The detector recorded 54/80 correct single-object prompts and 3/20 correct two-object prompts, for a mean category accuracy of **0.4125**. [GenEval protocol](../../../evaluation/geneval/README.md)
