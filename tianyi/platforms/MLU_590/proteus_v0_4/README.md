# Proteus v0.4 on MLU590

[Proteus v0.4](https://huggingface.co/dataautogpt3/ProteusV0.4) is an SDXL text-to-image model. The runner downloads the original FP16 pipeline weights from Hugging Face and uses the [A100 negative prompt and sampling settings](../../../models/proteus_v0_4/config.json). At 1024 × 1024, the 20 KDPM2 ancestral steps take 39 UNet calls with guidance 4.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. On the same A100 host, run this command with Diffusers 0.36.0 to cache the KDPM2 coefficients. If the hosts have separate caches, copy `kdpm2-scaled-linear-20.npz` to `$HF_HOME/tianyi/a100-sincos/` on MLU590.

```sh
python3 -m tianyi.platforms.MLU_590.proteus_v0_4.schedule
```

Generate an image on MLU590.

```sh
bash tianyi/platforms/MLU_590/proteus_v0_4/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model proteus_v0_4
```
