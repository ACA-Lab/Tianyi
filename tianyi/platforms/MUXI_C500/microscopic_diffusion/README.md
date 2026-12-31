# Microscopic Diffusion on MetaX C500

[Microscopic Diffusion](https://huggingface.co/Fictiverse/Stable_Diffusion_Microscopic_model)
uses the same GenEval prompts as the [A100 runner](../../../models/microscopic_diffusion/README.md).
The first 100 prompts use CPU seeds 42–141.

## Inference

The C500 runner loads the FP16 checkpoint with the standard text encoder.
It uses the archived computation for 52 biased 3 × 3 UNet convolutions.
Each layer unfolds image patches, accumulates the dot products in FP32,
casts to FP16 and adds the FP16 bias.

[Build the shared image and select a C500](../README.md#setup). The first
run downloads the checkpoint from Hugging Face. The runner uses the
[A100 settings](../../../models/microscopic_diffusion/config.json) for
512 × 512 images, FP16 weights, 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/microscopic_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates images for the
first 100 prompts with CPU seeds 42–141. The CPU detector scores the objects
in the original prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model microscopic_diffusion
```

The [archived replay](replay/README.md) reproduces the earlier
`repair-20261231-det658` experiment. That experiment prepended the model
trigger word to each prompt and has its own input trace.
