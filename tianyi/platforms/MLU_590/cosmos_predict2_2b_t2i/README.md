# Cosmos Predict2 2B Text2Image on MLU590

Cosmos Predict2 2B generates images from text and uses NVIDIA's Cosmos Guardrail to check prompts and postprocess images. This entry generates 1360 × 768 images in BF16 with 35 denoising steps, guidance 7 and CPU-seeded noise. The pipeline offloads inactive components to CPU. [Model](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image/tree/acdb5fde992a73ef0355f287977d002cbfd127e0) · [Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail/tree/cf03c0395fac8c4de386c0bdab12cc4fc8d66362)

## Inference

Accept NVIDIA's terms for the model and Guardrail on Hugging Face and export `HF_TOKEN`. Run from the repository root with the shared MLU590 image. The first run downloads the model and both Guardrail checkpoints.

```sh
bash tianyi/platforms/MLU_590/cosmos_predict2_2b_t2i/run.sh \
  --prompt 'a photo of a bench under a tree' --seed 42 --output /outputs/cosmos_predict2_2b_t2i/sample.png
```

## Evaluation

GenEval uses 100 prompts with seeds 42–141. The archived MLU590 run generated 99 images and scored **0.9875** with the CPU scorer in the shared image. The score counts one Guardrail refusal as incorrect. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cosmos_predict2_2b_t2i
```

Images, refusals and `geneval_metrics.json` go to `outputs/cosmos_predict2_2b_t2i/geneval100-mlu590/`.
