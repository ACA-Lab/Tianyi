# Kohaku XL Epsilon on MetaX C500

[Kohaku XL Epsilon](https://huggingface.co/KBlueLeaf/Kohaku-XL-Epsilon)
is an SDXL model for anime illustrations. It uses the
[A100 configuration](../../../models/kohaku_xl_epsilon/config.json) to
generate 512 × 512 images in 50 Euler steps with guidance 7.5. C500 uses
FP16 weights, FP32 accumulation in the U-Net and FP32 VAE decoding.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the
repository root. The first run downloads the model components from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/kohaku_xl_epsilon/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_epsilon/bench.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on all 553 prompts
with CPU seeds 42–594. The overall score averages six category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kohaku_xl_epsilon --full
```
