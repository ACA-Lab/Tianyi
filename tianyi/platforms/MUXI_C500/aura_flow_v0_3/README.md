# AuraFlow v0.3 on MetaX C500

AuraFlow v0.3 is a flow-based model for generating images from text. The C500 launcher uses the A100 pipeline with an FP16 text encoder and transformer and an FP32 VAE decoder. Both platforms use 768 × 768 output, 20 FlowMatch Euler steps, guidance 3.5, and a seeded GPU generator. [Published model](https://huggingface.co/fal/AuraFlow-v0.3/tree/2cd8588f04c886002be4571697d84654a50e3af3)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/aura_flow_v0_3/run.sh \
  --prompt 'a red canoe beside a mountain lake' --seed 42 --output /outputs/lake.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.79375** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aura_flow_v0_3
```
