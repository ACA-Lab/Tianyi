# El Dorado on MLU590

[El Dorado](https://huggingface.co/deadman44/SD_Anime_Merged_Models/tree/796f79d30caa4b3b53b1f7014816fc0225376279) is an SD 1.5 checkpoint for anime illustrations. The [A100 configuration](../../../models/el_dorado/config.json) pins the checkpoint, SD 1.5 YAML, CLIP text encoder and tokenizer. The first run downloads them from Hugging Face.

## Inference

Both platforms use FP16, 20 PNDM steps and guidance 7.5 at 512 × 512. Each uses its own device generator, so the same seed can produce different images.

```sh
bash tianyi/platforms/MLU_590/el_dorado/run.sh \
    --prompt 'a castle on a hill at sunset' --seed 42 \
    --output /outputs/el_dorado/castle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU scorer counted 76/80 single-object and 9/20 two-object matches on the MLU images. Mean category accuracy was **0.70000** on MLU590 and **0.70625** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model el_dorado
```
