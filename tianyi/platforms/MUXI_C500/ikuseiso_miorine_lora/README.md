# Miorine Rembran LoRA on MetaX C500

[Ikuseiso’s collection](https://huggingface.co/ikuseiso/Personal_Lora_collections)
contains several Stable Diffusion adapters. This runner loads
[`character/Miorine_Rembran.safetensors`](https://huggingface.co/ikuseiso/Personal_Lora_collections/blob/3bb101f288339ad7b39c36e5f30833c2107d58ca/character/Miorine_Rembran.safetensors)
into the text encoder and UNet. C500 tiles the base projections in FP16
and keeps the adapter active at the scale used by the [A100 pipeline](../../../models/ikuseiso_miorine_lora/infer.py).

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5),
[CLIP](https://huggingface.co/unsloth/FLUX.1-schnell/tree/main/text_encoder)
and the adapter from Hugging Face. The sampler generates a 512 × 512 image
with 50 PNDM steps and guidance 7.5. The text encoder and UNet use FP16,
and the VAE decodes in FP32.

```sh
bash tianyi/platforms/MUXI_C500/ikuseiso_miorine_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141 and an empty negative prompt. It scores the generated
images on the selected C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ikuseiso_miorine_lora
```
