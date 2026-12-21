# FuzzyHazel on MLU590

[FuzzyHazel](https://huggingface.co/Lucetepolis/FuzzyHazel) is a text-to-image checkpoint. The launcher downloads the model and the [EasyNegative embedding](https://huggingface.co/datasets/gsdf/EasyNegative) from Hugging Face.

## Inference

The [ComfyUI workflow](../../../models/fuzzyhazel/workflow.json) starts at 768 × 512 with 28 DPM++ 2M steps, then upsamples the latent to 1152 × 768 and runs 14 more steps at denoise 0.6. Both stages use Karras scheduling, CFG 7 and the same seed.

```bash
bash tianyi/platforms/MLU_590/fuzzyhazel/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/fuzzyhazel/bench.png
```

## [GenEval](../../../../evaluation/geneval/README.md)

With the first 100 prompts and seeds 42–141, FuzzyHazel scored **0.60000** on MLU590 and **0.61875** on A100. The 100 MLU590 detector decisions matched the original evaluation.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model fuzzyhazel
```
