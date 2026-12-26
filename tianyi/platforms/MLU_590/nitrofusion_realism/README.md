# NitroSD-Realism on MLU590

[NitroFusion](https://huggingface.co/ChenDY/NitroFusion) replaces the [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) UNet to generate a 1024 × 1024 image in one step. The [A100 scheduler](../../../models/nitrofusion_realism/infer.py) passes timestep 249 to the UNet and uses 999 for the LCM update. Guidance is zero.

## Inference

Prepare the [shared A100 noise tables](../chronoedit_14b/README.md#inference) once. The runner downloads the base components and NitroSD-Realism weights from Hugging Face. It reconstructs the initial FP16 noise from the seed and runs the model on one MLU590.

```sh
bash tianyi/platforms/MLU_590/nitrofusion_realism/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate the 100 [GenEval](../../../../evaluation/geneval/README.md) images with seeds 42–141 and score them with the CPU detector.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nitrofusion_realism
```

Both platforms scored 79/80 on single objects and 16/20 on pairs. The two categories carry equal weight, giving a mean of 0.89375.
