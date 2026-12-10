# InstantX FLUX.1-dev IP-Adapter

The author's SigLIP adapter conditions FLUX.1-dev on a style reference. The A100 run used BF16, 128 image tokens, adapter scale 0.7, 12 steps and guidance 3.5 at 512 × 768. Weights download from Hugging Face and ModelScope. [Adapter and sample reference](https://huggingface.co/InstantX/FLUX.1-dev-IP-Adapter/tree/e44c6d889c951cac03ac806991e8d46c9ce1ddba) · [Base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/tree/7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/instantx_flux_ip_adapter/run.sh --image /workspace/tianyi/models/instantx_flux_ip_adapter/bench.jpg \
    --prompt 'a photo of a bench' --output /outputs/bench.png
python3 evaluation/geneval/evaluate.py --model instantx_flux_ip_adapter
```

The GenEval100 run used the author's mosaic image for all 100 prompts and scored **0.11875**. The metric measures object and prompt adherence under that fixed reference. [GenEval protocol](../../../evaluation/geneval/README.md)
