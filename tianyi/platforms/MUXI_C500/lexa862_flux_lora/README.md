# lexa862 FLUX LoRA on MetaX C500

[lexa862 FLUX LoRA](https://huggingface.co/lexa862/NSFWmodel) is a FLUX.1-dev adapter. The runner loads the adapter from Hugging Face and the [base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope. It keeps the VAE in FP32 and offloads the FP16 denoiser and text encoders to the CPU between calls.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. The runner reads the
[A100 configuration](../../../models/lexa862_flux_lora/config.json) for
1024 × 1024 images, 28 FlowMatch Euler steps, guidance 3.5 and a maximum
sequence length of 256 tokens.

```sh
bash tianyi/platforms/MUXI_C500/lexa862_flux_lora/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts. Both platforms use a CPU generator with
seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lexa862_flux_lora
```
