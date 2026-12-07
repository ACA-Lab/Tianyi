# AuraFlow v0.2 on MetaX C500

AuraFlow v0.2 generates images from text with a flow-based transformer. C500 reuses the A100 pipeline with CPU offload, an FP16 text encoder and transformer, and FP32 VAE decoding. Both platforms generate 512 × 512 images with 20 FlowMatch Euler steps, guidance 3.5, and a seeded CPU generator. [Published model](https://huggingface.co/fal/AuraFlow-v0.2/tree/ea13150f559b7f85d2c5959297f7de10325584b4)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/aura_flow_v0_2/run.sh \
  --prompt 'a small observatory above a cloudy valley' --seed 42 --output /outputs/valley.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.79375** on C500 and **0.81875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aura_flow_v0_2
```
