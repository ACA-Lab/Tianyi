# Replicant v1.0

The archived A100 benchmark used the full Replicant v1.0 checkpoint in FP16 with Stable Diffusion 2.1 component configs. It generated 512 × 512 images with 50 PNDM steps, epsilon prediction, guidance scale 7.5 and a seeded CPU generator. The author-style single-image validation used a different scheduler and prediction type. The score below describes the PNDM run. [Model release](https://huggingface.co/gsdf/Replicant-V1.0/tree/3790fbea66864a5edfc70b4676d683f452e4a8b5) · [Stable Diffusion 2.1 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files?Revision=e68d85a790bc000dc42b89ba6a826ac132982e21) · [Generation settings](config.json)

```bash
bash tianyi/models/replicant_v1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v1_0/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.06875**, with 11 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model replicant_v1_0
```
