# Flex.1-alpha

Load the single checkpoint containing the denoiser, text encoders and VAE. The ComfyUI 0.18.5 A100 workflow sampled 1024 × 1024 images with 28 Euler steps, the simple schedule, embedded FLUX guidance 3.5, sampler CFG 1 and zeroed negative conditioning. [Checkpoint](https://huggingface.co/ostris/Flex.1-alpha/tree/5dd0b1bc2a9421b891abcf7c9218993f696dd550) · [Workflow](workflow.json)

```sh
bash tianyi/models/flex_1_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flex_1_alpha/bench.png
```

GenEval accepted 78/80 single-object images and 12/20 two-object images. Mean category accuracy was **0.7875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flex_1_alpha
```
