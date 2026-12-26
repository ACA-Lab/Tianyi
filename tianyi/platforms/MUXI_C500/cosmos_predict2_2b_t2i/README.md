# Cosmos Predict2 2B Text2Image on MetaX C500

Built on NVIDIA Cosmos. The model generates 1360 × 768 images from text in BF16 with 35 denoising steps. It uses the same Cosmos Guardrail and seeded CPU generator on C500 and A100. [Model](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image/tree/acdb5fde992a73ef0355f287977d002cbfd127e0) · [Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail) · [Generation settings](../../../models/cosmos_predict2_2b_t2i/config.json)

Accept the Hugging Face terms for both NVIDIA repositories, set `HF_TOKEN` and select the allocated render node with `MUXI_RENDER_DEVICE`. The first run downloads the checkpoint and guardrail into the Hugging Face cache. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/cosmos_predict2_2b_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/cosmos.png
```

The 100-prompt GenEval run scored **0.9875** on each platform. The evaluator counts a refusal as incorrect and keeps all 100 prompts in the denominator. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cosmos_predict2_2b_t2i
```
