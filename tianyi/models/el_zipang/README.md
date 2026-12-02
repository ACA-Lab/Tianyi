# El Zipang

Generate one image on an A100.

```sh
bash tianyi/models/el_zipang/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/el_zipang/bench.png
```

The archived run loaded `El Zipang_pruned_fp16.safetensors` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The archive loaded the checkpoint in FP16 and promoted its bundled VAE to FP32 for decoding. It generated 512 × 512 images using 50 DDIM steps, guidance 7.5 and a seeded CPU generator. [Model checkpoint](https://huggingface.co/deadman44/SD_Photoreal_Merged_Models/tree/404c2b825a9e054aee9b46af636bd8eb706996f1) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model el_zipang
```

The archived run scored 80/80 for single objects and 12/20 for two objects. The mean category accuracy is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
