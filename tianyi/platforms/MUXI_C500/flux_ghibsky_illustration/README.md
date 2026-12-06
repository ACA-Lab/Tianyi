# FLUX Ghibsky Illustration on MetaX C500

Ghibsky Illustration is a FLUX.1-dev LoRA for illustrated images. The C500 launcher uses the A100 inference code and downloads the pinned base model and LoRA on first run. Both platforms use FP16 inference with an FP32 VAE, CPU offload, and the same 28-step FlowMatch Euler schedule and CPU seeds for 1024 × 1024 images. [LoRA release](https://huggingface.co/aleksa-codes/flux-ghibsky-illustration/tree/0b7df1ab6b8e34c814be68c13a64b57f37213aeb) · [Inference settings](../../../models/flux_ghibsky_illustration/config.json)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MUXI_C500/flux_ghibsky_illustration/run.sh --prompt 'an illustration of a bench under a flowering tree' --seed 42 --output /outputs/flux_ghibsky_illustration/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_ghibsky_illustration
```

The accepted GenEval score was 0.84375 on both platforms. The [GenEval guide](../../../../evaluation/geneval/README.md) covers the same 100-prompt subset and detector setup.
