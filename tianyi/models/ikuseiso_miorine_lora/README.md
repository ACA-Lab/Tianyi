# Miorine Rembran LoRA

This SD 1.5 adapter is part of [ikuseiso’s collection](https://huggingface.co/ikuseiso/Personal_Lora_collections/blob/3bb101f288339ad7b39c36e5f30833c2107d58ca/character/Miorine_Rembran.safetensors). It uses Stable Diffusion 1.5 with the Miorine Rembran weights specified in [config.json](config.json). The first run downloads both from Hugging Face.

## Inference

```sh
bash tianyi/models/ikuseiso_miorine_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model ikuseiso_miorine_lora
```

[GenEval](../../../evaluation/geneval/) uses 100 prompts at 512 × 512 with 50 PNDM steps and guidance 7.5. The CPU generator uses seeds 42–141.
