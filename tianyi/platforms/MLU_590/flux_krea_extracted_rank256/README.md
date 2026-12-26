# FLUX Krea Extracted LoRA on MLU590

The [rank-256 adapter](https://huggingface.co/vafipas663/flux-krea-extracted-lora/tree/2c4443a4664b70ef9cf12d9a343b7c1147052e67) brings the look of FLUX.1 Krea to FLUX.1-dev.
The [A100 workflow](../../../models/flux_krea_extracted_rank256/workflow.json)
applies the adapter at strength 1 to the transformer and leaves both text encoders unchanged.

## Inference

Accept the [FLUX.1-dev license](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and set `HF_TOKEN` before running the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the pinned weights from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/flux_krea_extracted_rank256/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms generate 512 × 512 images with 20 Euler steps, the simple schedule,
CFG 1 and FLUX guidance 3.5. The transformer and VAE use BF16, and the text encoders use FP16.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_krea_extracted_rank256
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages the single-object and two-object accuracies.
