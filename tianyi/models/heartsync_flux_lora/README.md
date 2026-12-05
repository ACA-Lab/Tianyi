# Heartsync FLUX LoRA

```sh
tianyi/models/heartsync_flux_lora/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model heartsync_flux_lora
```

The A100 run applied the adapter at weight 1.0 to FLUX.1-dev with model CPU offload, FP16 denoising and FP32 VAE decoding. It generated 1024 × 1024 images with 28 steps, guidance 3.5 and a seeded CPU generator. [Adapter](https://huggingface.co/Heartsync/Flux-NSFW-uncensored/tree/328160f16bc4072cf2bb7ee162d77f3b9b5f786c)

Run `M000806-t2i-02` scored **0.8875** on the first 100 GenEval prompts. It passed 78 of 80 single-object prompts and 16 of 20 two-object prompts. [GenEval protocol](../../../evaluation/geneval/README.md)
