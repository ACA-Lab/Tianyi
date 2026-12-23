# NeverEnding Dream 1.22

[NeverEnding Dream 1.22](https://huggingface.co/Lykon/NeverEnding-Dream/tree/239d0482dc703082d1b2b1a7b6051790ecd6d28c) is a Stable Diffusion 1.5 checkpoint with a built-in VAE. The [author’s example](https://civitai.com/images/707803) uses 20 DPM++ SDE Karras steps, guidance 9.0 and 512 × 768 output. Both runners use the penultimate CLIP layer (`clip_skip=1` in Diffusers) and sample the initial and SDE noise on CPU.

## Inference

The launcher downloads the checkpoint and SD 1.5 configuration from Hugging Face.

```bash
bash tianyi/models/never_ending_dream_1_22/run.sh --prompt 'a mountain village in early spring' --seed 42 --output /outputs/never_ending_dream_1_22/sample.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141.

```bash
python3 evaluation/geneval/evaluate.py --model never_ending_dream_1_22
```
