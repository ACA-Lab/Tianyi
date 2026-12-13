# Lametta on MLU590

[Lametta v2012](https://huggingface.co/Lasorco/lametta/tree/a4b6f8b45a731f488eb22180a8b60326a1794a2c) is a Stable Diffusion 1.5 model for illustrations.
It uses the checkpoint’s own CLIP encoder, U-Net and ClearVAE Variant in FP16.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the checkpoint from Hugging Face and the pipeline configuration from ModelScope.

```sh
bash tianyi/platforms/MLU_590/lametta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lametta.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model lametta
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
The [A100 settings](../../../models/lametta/config.json) generate one 512 × 512 image per prompt with 50 DDIM steps, guidance 7.5 and an empty negative prompt.
Both platforms draw initial noise on the CPU with seeds 42–141.
