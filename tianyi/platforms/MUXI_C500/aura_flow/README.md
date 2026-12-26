# AuraFlow on MetaX C500

AuraFlow is a flow-based text-to-image model. C500 places the A100 pipeline components on one card and keeps the text encoder and transformer in FP16 with FP32 VAE decoding. Both platforms generate 512 × 512 images with 50 FlowMatch Euler steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/fal/AuraFlow/tree/f16d500f22e8689f10581936c6a453d7c6fe646a)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/aura_flow/run.sh \
  --prompt 'sunlight on a quiet city street' --seed 42 --output /outputs/street.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.83125** on C500 and **0.80625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aura_flow
```
