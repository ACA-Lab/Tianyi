# SDXL Perturbed Attention Guidance on MLU590

[Perturbed Attention Guidance](https://huggingface.co/multimodalart/sdxl_perturbed_attention_guidance/tree/5c21c5cec8df3de648cc8699a4a4d837a8409c77) compares the UNet prediction with a second prediction that perturbs attention in the middle block. The [shared configuration](../../../models/sdxl_perturbed_attention_guidance/config.json) uses 25 Euler steps, guidance 4 and PAG scale 3 at 1024 × 1024. The pipeline runs in FP16 and decodes with the VAE in FP32.

## Inference

The first run downloads the author's pipeline and SDXL Base 1.0 from Hugging Face. To reproduce the A100 initial noise on a fresh cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with PyTorch 2.6.0+cu124. Share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```sh
bash tianyi/platforms/MLU_590/sdxl_perturbed_attention_guidance/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_perturbed_attention_guidance
```

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt with seeds 42–141. The CPU evaluator averages the accuracies for the 80 single-object and 20 two-object prompts.
