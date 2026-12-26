# Boreal FLUX Dev v2 on MLU590

[Boreal v2](https://huggingface.co/kudzueye/boreal-flux-dev-v2/tree/c98240f43dfe45db68560625097d1a5b01c53150) is a photography LoRA for FLUX.1-dev. Include `photo` in the prompt. The [A100 preset](../../../models/boreal_flux_dev_v2/config.json) uses the adapter at its default strength.

## Inference

Run from the repository root. The launcher downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/boreal_flux_dev_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boreal_flux_dev_v2/bench.png
```

A CPU generator supplies the initial noise. MLU590 runs 28 denoising steps in FP16 at 1024 × 1024 with guidance 3.5 and decodes the image with the FP32 VAE.

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model boreal_flux_dev_v2
```

The [100 GenEval prompts](../../../../evaluation/geneval/README.md) already contain `photo`. The evaluator uses seeds 42–141 and averages the single-object and two-object accuracies.
