# FLUX Dev Panorama 2 on MLU590

[FLUX Dev Panorama 2](https://huggingface.co/jbilcke-hf/flux-dev-panorama-lora-2/tree/feb46ba450f16bcd8ea308e238e2201d980fedc1) is a FLUX.1-dev LoRA for panoramic scenes. The launcher downloads the adapter from Hugging Face and the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Both platforms apply the LoRA at inference time without merging it into the base weights. The VAE decodes in FP16. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/flux_dev_panorama_2/run.sh \
    --prompt 'a panorama of a coastal village at dawn' --seed 42 --output /outputs/flux_dev_panorama_2/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/flux_dev_panorama_2/config.json) for the first 100 prompts. It generates one 512 × 512 image per prompt with seeds 42–141, 50 FlowMatch Euler steps and guidance 7.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_dev_panorama_2
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU in the same container. The scores were **0.83750** on MLU590 and **0.83750** on A100.
