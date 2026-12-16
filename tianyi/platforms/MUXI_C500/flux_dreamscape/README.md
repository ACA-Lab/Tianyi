# FLUX Dreamscape on MetaX C500

[Dreamscape](https://huggingface.co/bingbangboom/flux_dreamscape) is a text-to-image LoRA for FLUX.1-dev. The launcher uses Diffusers 0.35.2 from the shared image to load the adapter from Hugging Face and the BF16 base model from ModelScope with CPU offload. C500 uses a Philox implementation to map each device seed to the initial latent noise.

```sh
bash tianyi/platforms/MUXI_C500/flux_dreamscape/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dreamscape/bench.png
```

The [shared configuration](../../../models/flux_dreamscape/config.json) uses 20 FlowMatch Euler steps, guidance 3.5 and a 256-token limit at 512 × 512. On the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md), C500 scored **0.81250** and A100 scored **0.83125**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dreamscape
```
