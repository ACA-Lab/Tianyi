# FHDR FLUX on MLU590

[FHDR](https://huggingface.co/kpsss34/FHDR_Uncensored/tree/c18209de1387d7de8c0b34e13f6c536e5b469d3d) is a FLUX text-to-image checkpoint. Accept the repository terms and set `HF_TOKEN` before the first run.

## Inference

Generate a 1024 × 1024 image with 40 FlowMatch Euler steps and guidance 4.0.
The pipeline runs in BF16 on one MLU590 and keeps idle components in host memory.

```bash
bash tianyi/platforms/MLU_590/fhdr_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fhdr_flux/bench.png
```

## GenEval

The evaluator uses the same settings for the first 100 prompts, with CPU seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model fhdr_flux
```
