# QwenImage Rebalance V1 on MetaX C500

Rebalance V1 is a Qwen-Image text-to-image checkpoint. It combines the
[Rebalance transformer](https://huggingface.co/lrzjason/QwenImage-Rebalance/tree/cefe3c0028ebd607d7cecc7379bd0a78eb314493)
with the [Lightning V2 adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)
and the [Qwen-Image text encoder and VAE](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6).
Both platforms use the FP8 transformer with BF16 sampling, eight Euler steps,
the beta schedule, and guidance 1 for 896 × 1536 images.

## Inference

[Build the shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE` to
the allocated render node. The first run downloads the weights from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/qwen_image_rebalance_v1/run.sh \
  --prompt 'A green bicycle leaning against a brick wall' --seed 42 \
  --output /outputs/qwen_image_rebalance_v1/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. It averages the single-object and two-object accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_rebalance_v1
```
