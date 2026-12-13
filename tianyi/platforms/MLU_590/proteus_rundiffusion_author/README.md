# Proteus RunDiffusion on MLU590

[Proteus RunDiffusion](https://huggingface.co/dataautogpt3/Proteus-RunDiffusion/tree/d65461fa756243981751c2cc895889af911bb045) is an SDXL model with a fine-tuned text encoder for a wider range of image styles.
The first run downloads the Diffusers components from Hugging Face.

## Inference

The [preset](../../../models/proteus_rundiffusion_author/config.json) runs in FP16 at 768 × 768 with 20 Euler ancestral steps.
It uses the author's guidance of 8.5 for standard prompts and a short negative
prompt. SDXL takes the penultimate CLIP layer by default.

```sh
bash tianyi/platforms/MLU_590/proteus_rundiffusion_author/run.sh --prompt 'a photo of a red bicycle near a canal' --seed 42 --output /outputs/proteus.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
Both platforms draw the initial and ancestral noise with a CPU generator.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model proteus_rundiffusion_author
```
