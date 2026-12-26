# Diroverflo FLUX.2 Klein 9B LoRA on MLU590

The [v2 LoRA](https://huggingface.co/diroverflo/FLux_Klein_9B_NSFW/tree/09def2b28f05592b00abc75f4846e23938d4483f) adapts [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) for text-to-image generation. It runs at
scale 1.0 with the [A100 settings](../../../models/diroverflo_flux_klein_9b/config.json).
The pipeline stays on one MLU590 in FP16. A CPU generator supplies the initial noise.

## Inference

Accept the base model terms on Hugging Face and set `HF_TOKEN` before the
first run. From the repository root, run the following command with the
[MLU590 image](../../../../dockerfiles/README.md#mlu590-images). It downloads
the base model and adapter, then generates a 512 × 512 image in 50 steps
with guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/diroverflo_flux_klein_9b/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) generates one image for each of
100 prompts with seeds 42–141. The MLU590 scorer averages the single-object
and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model diroverflo_flux_klein_9b
```
