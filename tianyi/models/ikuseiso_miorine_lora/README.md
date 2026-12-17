# Miorine Rembran LoRA

This SD 1.5 adapter is part of [ikuseiso’s collection](https://huggingface.co/ikuseiso/Personal_Lora_collections/blob/3bb101f288339ad7b39c36e5f30833c2107d58ca/character/Miorine_Rembran.safetensors). The original GenEval loader picked the first LoRA it found. Pinning Miorine Rembran reproduced the archived PNGs at indices 0, 1, 4, 80 and 99 on A100. The [Vergil example](../ikuseiso_vergil_lora/) uses a different file from the same collection.

## Inference

```sh
bash tianyi/models/ikuseiso_miorine_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model ikuseiso_miorine_lora
```

[GenEval](../../../evaluation/geneval/) uses 100 prompts at 512 × 512 with 50 PNDM steps and guidance 7.5. The A100 reference score is 0.625.
