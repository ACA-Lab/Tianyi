# FLUX Krea Extracted LoRA, rank 256

Apply the rank-256 Krea adapter to FLUX.1-dev at strength 1.0 on one A100. The ComfyUI graph loads the transformer in BF16 and releases the sampling models before VAE decoding. The archived run generated 512 × 512 images with 20 Euler steps on the simple schedule, CFG 1 and FLUX guidance 3.5. [Adapter](https://huggingface.co/vafipas663/flux-krea-extracted-lora/tree/2c4443a4664b70ef9cf12d9a343b7c1147052e67) · [Workflow](workflow.json)

```sh
bash tianyi/models/flux_krea_extracted_rank256/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_krea_extracted_rank256/bench.png
```

GenEval accepted 80/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_krea_extracted_rank256
```
