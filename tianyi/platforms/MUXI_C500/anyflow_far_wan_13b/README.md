# AnyFlow FAR Wan 1.3B on MetaX C500

[AnyFlow FAR](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers/tree/915af337434035df8545797ecc910d79fa78cf29)
generates video in chunks and reuses attention keys and values between them.
The text encoder and transformer load in BF16. The VAE and the transformer's
designated FP32 layers keep full precision.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
checkpoint from Hugging Face. Four FlowMap steps with guidance 1 produce
81 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/anyflow_far_wan_13b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/anyflow.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts
and seeds 42–56 as A100. The reported score averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_far_wan_13b
```
