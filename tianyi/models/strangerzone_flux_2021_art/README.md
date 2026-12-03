# StrangerZone FLUX Ultimate LoRA Collection (2021 Art)

Generate an image with the collection's `2021-Art.safetensors` and StableDiffusionVN's FLUX Dev v1 checkpoint. The ComfyUI graph loads both model and CLIP LoRA strengths at 1.0 and uses one A100, 512 × 512 pixels, 20 Euler steps, the simple schedule and CFG 1.0. [Collection](https://huggingface.co/strangerzonehf/Flux-Ultimate-LoRA-Collection/tree/e2583267514bab250c754df20dfc6f2f0af3db6e) · [Checkpoint](https://huggingface.co/StableDiffusionVN/Flux/tree/73676cc30fb036cb8d2d88d4b309175a62563b39) · [Workflow](workflow.json)

```sh
bash tianyi/models/strangerzone_flux_2021_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_2021_art/bench.png
```

The archived run supplied the 100 unmodified GenEval prompts. The detector accepted 78/80 single-object and 13/20 two-object images for mean category accuracy **0.8125**. The score measures object-count adherence with the 2021 Art adapter loaded. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_2021_art
```
