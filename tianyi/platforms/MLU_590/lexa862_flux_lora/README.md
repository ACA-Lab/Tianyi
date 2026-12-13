# lexa862 FLUX LoRA on MLU590

This [LoRA](https://huggingface.co/lexa862/NSFWmodel/tree/9a73d0006e0b550523c38cc264c9dda167c23dd9) adapts FLUX.1-dev for text-to-image generation.
The text encoders and transformer run in FP16 on MLU590. The VAE decodes in FP32.
Model CPU offload moves each component to the card when needed.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads FLUX.1-dev from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/lexa862_flux_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lexa862_flux_lora.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model lexa862_flux_lora
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts unchanged.
The [A100 configuration](../../../models/lexa862_flux_lora/config.json) sets the image size to 1024 × 1024, guidance to 3.5 and the T5 sequence length to 256.
Both platforms use 28 FlowMatch Euler steps and CPU seeds 42–141.
