# SRPO Refine FP8 on MetaX C500

[SRPO Refine](https://huggingface.co/wikeeyang/SRPO-Refine-Quantized-v1.0)
is a quantized FLUX model for text-to-image generation. The runner uses the
[author's workflow](https://huggingface.co/wikeeyang/SRPO-Refine-Quantized-v1.0/blob/09b3d7ace812d997019d799e05b12307601dc6e3/workflow.png)
at 768 × 1024 with 25 Euler steps, the beta schedule, CFG 1 and FLUX guidance 3.5.

The paired run uses [CLIP-GmP](https://huggingface.co/zer0int/CLIP-GmP-ViT-L-14)
and [FLAN T5](https://huggingface.co/silveroxides/CLIP-Collection) at the
revisions in [config.json](config.json). The author lists CLIP under a local
filename, so we used the same public checkpoint on both platforms.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned card. The runner fetches the FLUX
checkpoint and both text encoders from Hugging Face and the VAE from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/srpo_refine_fp8/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

For a matching A100 run, use this entry point with the A100 launcher. The
[earlier A100 workflow](../../../models/srpo_refine_fp8/README.md) uses 28 steps
at 768 × 768 and different text encoders.

```sh
bash scripts/run_a100.sh a100-cu124-ltx python -m tianyi.platforms.MUXI_C500.srpo_refine_fp8.infer \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. Run generation and scoring with the same command.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model srpo_refine_fp8
```

For the [paired A100 evaluation](../../../../evaluation/geneval/MUXI_C500.md#srpo-refine-fp8-on-a100),
reuse the C500 requests and run the same 25-step workflow on A100.
