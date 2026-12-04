# Cosmos Predict2 2B Text2Image

NVIDIA's Diffusers checkpoint runs on one A100 at 1360 × 768 with BF16, 35 steps, a seeded CPU generator, and the native Cosmos Guardrail. The launcher uses the shared CUDA 12.4 inference image. Accept the NVIDIA model terms on Hugging Face and set `HF_TOKEN` for automatic downloads. [Model](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image/tree/acdb5fde992a73ef0355f287977d002cbfd127e0) · [Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail) · [Generation settings](config.json)

```bash
bash tianyi/models/cosmos_predict2_2b_t2i/run.sh --prompt 'a photo of a bench' --output /outputs/bench.png
python3 evaluation/geneval/evaluate.py --model cosmos_predict2_2b_t2i
```

The archived GenEval100 score was **0.9875**. GenEval scored 99 generated images and counted one prompt refused by the guardrail as incorrect. The score is the mean of 78/80 single-object and 20/20 two-object results. [GenEval protocol](../../../evaluation/geneval/README.md)
