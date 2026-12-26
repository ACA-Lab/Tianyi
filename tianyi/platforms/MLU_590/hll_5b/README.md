# HLL-5b on MLU590

[HLL-5b](https://huggingface.co/CluelessC/hll-test) is a Stable Diffusion 1.x text-to-image checkpoint. The [A100 configuration](../../../models/hll_5b/config.json) sets PNDM to 20 steps with guidance 7.5. PNDM evaluates the UNet 21 times because it repeats the second timestep.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the FP16 checkpoint, CLIP and the original model configuration from Hugging Face. It writes one 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/hll_5b/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts with seeds 42–141. The CPU scorer averages the single-object and two-object accuracies. Both MLU590 and A100 scored **0.64375**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hll_5b
```
