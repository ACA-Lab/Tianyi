# Boreal FLUX Dev v0.4 on MLU590

[Boreal](https://huggingface.co/kudzueye/Boreal/tree/5a334b706f9ebd02d341a90e09cbeebf5e6c8e78) is a photography LoRA for FLUX.1-dev. The launcher downloads the base from ModelScope and the v0.4 adapter from Hugging Face. Include `photo` in the prompt to activate the style.

## Inference

Run from the repository root using the [MLU590 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MLU_590/boreal_flux_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boreal_flux_dev/bench.png
```

The [A100 preset](../../../models/boreal_flux_dev/config.json) uses BF16, 512 × 512 pixels, 20 steps and guidance 3.5. MLU590 generates the initial noise using the A100 Philox sequence. Rounding can differ between devices.

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model boreal_flux_dev
```

All 100 [GenEval prompts](../../../../evaluation/geneval/README.md) already contain `photo`. The evaluator uses them unchanged with seeds 42–141 and averages the single-object and two-object accuracies.
