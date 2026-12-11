# SRPO Refine FP8 on MLU590

SRPO Refine is a FLUX.1-dev text-to-image checkpoint. It shares the A100 ComfyUI graph and generates 768 × 768 images with 28 Euler steps, the simple schedule and guidance 3.5. The loader converts the FP8 weights to their exact BF16 values before inference on one 80 GiB MLU590. The first run downloads the model, CLIP-L and T5-XXL from Hugging Face and the VAE from ModelScope. [Checkpoint](https://huggingface.co/wikeeyang/SRPO-Refine-Quantized-v1.0/tree/09b3d7ace812d997019d799e05b12307601dc6e3) · [Workflow](../../../models/srpo_refine_fp8/workflow.json)

```sh
bash tianyi/platforms/MLU_590/srpo_refine_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/srpo_refine_fp8/bench.png
```

The shared 100-prompt GenEval set is generated on MLU590 and scored on CPU. The archived scores were **0.89375** on MLU590 and **0.91875** on A100. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model srpo_refine_fp8
```
