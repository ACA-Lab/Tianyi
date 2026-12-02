# El Dorado

Generate an image on one A100.

```sh
bash tianyi/models/el_dorado/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/el_dorado/bench.png
```

The archived single-A100 run loaded `El Dorado.safetensors` with the SD 1.5 YAML, a separate CLIP text encoder and its tokenizer. It generated 512 × 512 images with 20 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. [Model weights](https://huggingface.co/deadman44/SD_Anime_Merged_Models/tree/796f79d30caa4b3b53b1f7014816fc0225376279) · [Component revisions and sampler settings](config.json)

Run and score the complete 100-image benchmark.

```sh
python3 evaluation/geneval/evaluate.py --model el_dorado
```

The archived run scored 77 of 80 single-object prompts and 9 of 20 two-object prompts correctly. The mean category accuracy is **0.70625**. The archive records full dataset coverage and leaves reference-baseline comparison pending. [GenEval protocol](../../../evaluation/geneval/README.md)
