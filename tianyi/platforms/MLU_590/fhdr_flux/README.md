# FHDR FLUX on MLU590

[FHDR FLUX](https://huggingface.co/kpsss34/FHDR_Uncensored/tree/c18209de1387d7de8c0b34e13f6c536e5b469d3d) is a FLUX text-to-image checkpoint. Accept the model terms on Hugging Face and export `HF_TOKEN` before the first download.

## Inference

One MLU590 keeps the pipeline on the card. The A100 runner offloads idle components to host memory. Both use FP16 denoising and FP32 VAE decoding.

```bash
bash tianyi/platforms/MLU_590/fhdr_flux/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/fhdr_flux/bench.png
```

## GenEval

The [settings](../../../models/fhdr_flux/config.json) match the A100 benchmark at 512 × 512 with 50 FlowMatch Euler steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.88125** on MLU590 and **0.85625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model fhdr_flux
```
