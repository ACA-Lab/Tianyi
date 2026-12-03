# SRPO Refine FP8

Use the publisher’s FP8 FLUX.1-dev SRPO checkpoint, CLIP-L, FP16 T5-XXL and the FLUX.1 autoencoder. The A100 workflow used 768 × 768 images, 28 euler steps, the simple schedule and guidance 3.5. [Checkpoint](https://huggingface.co/wikeeyang/SRPO-Refine-Quantized-v1.0/tree/09b3d7ace812d997019d799e05b12307601dc6e3) · [Workflow](workflow.json)

```sh
bash tianyi/models/srpo_refine_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/srpo_refine_fp8/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model srpo_refine_fp8
```
