# Lumina-Next SFT on MetaX C500

Lumina-Next SFT generates images from text using a diffusion transformer and a Gemma 2B text encoder. Both platforms use the native Euler sampler with 60 time points, guidance 4 and time shift 4 for 1024 × 1024 images. The denoiser runs in BF16 and the VAE decodes in FP32. C500 preserves the accepted Philox initial draw and computes its input projection in FP32 before returning BF16 activations. [Model release](https://huggingface.co/Alpha-VLLM/Lumina-Next-SFT/tree/eef10fd8f1ece376c511f2600d68e0e8fcff1d2c) · [Inference settings](../../../models/lumina_next_sft/config.json)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md). Accept the Gemma terms on Hugging Face and set `HF_TOKEN` to a token with access before the first run. [Gemma 2B](https://huggingface.co/google/gemma-2b)

```sh
bash tianyi/platforms/MUXI_C500/lumina_next_sft/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lumina_next_sft/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lumina_next_sft
```

The accepted GenEval scores on the same 100 prompts were 0.7125 on C500 and 0.6875 on A100. [GenEval setup](../../../../evaluation/geneval/README.md)
