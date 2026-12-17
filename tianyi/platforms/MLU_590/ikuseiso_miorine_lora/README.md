# Miorine Rembran LoRA on MLU590

This text-to-image model combines [ikuseiso’s Miorine Rembran adapter](https://huggingface.co/ikuseiso/Personal_Lora_collections/blob/3bb101f288339ad7b39c36e5f30833c2107d58ca/character/Miorine_Rembran.safetensors) with Stable Diffusion 1.5. The [shared configuration](../../../models/ikuseiso_miorine_lora/config.json) pins the adapter, EMA checkpoint and separate CLIP text encoder used in the A100 run.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the weights from Hugging Face. The MLU runs the text encoder and UNet in FP16 and decodes the image in FP32.

```sh
bash tianyi/platforms/MLU_590/ikuseiso_miorine_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ikuseiso_miorine_lora
```

[GenEval](../../../../evaluation/geneval/) generates 100 images at 512 × 512 using 50 PNDM steps, guidance 7.5 and CPU seeds 42–141. The CPU scorer counted 76 of 80 single-object prompts on both platforms. MLU590 matched 7 of 20 two-object prompts and A100 matched 6, giving category means of 0.650 and 0.625.
