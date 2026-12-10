# Hanbok FLUX LoRA on MetaX C500

Hanbok is a FLUX.1-dev adapter for generating images of traditional Korean
clothing. Both platforms use FP16 inference with FP32 VAE decoding, model CPU
offload and the same FlowMatch Euler scheduler. The archived configuration
uses 1024 × 1024 images, 28 steps, guidance 3.5 and a CPU seed generator.
[Hanbok adapter](https://huggingface.co/seawolf2357/hanbok/tree/50baf043eb36e5c73cb91dbb9bdd9549a09bb592) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

Build the shared C500 image and select the allocated render node. The launcher
downloads the pinned base and adapter on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/flux_hanbok_lora/run.sh \
  --prompt 'a portrait of a woman wearing a traditional Korean hanbok' --seed 42 \
  --output /outputs/hanbok.png
```

## Evaluation

The A100 and C500 evaluations use the first 100 GenEval prompts with seeds 42
through 141. C500 scores the generated images on CPU. The aligned run
scored 0.8875 on C500 and 0.8625 on A100.
[GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_hanbok_lora
```
