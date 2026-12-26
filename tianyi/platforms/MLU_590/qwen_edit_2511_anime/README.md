# Qwen Image Edit 2511 Anime on MLU590

This LoRA adds anime-style shading to Qwen Image Edit 2511. The launcher downloads the fixed base and adapter revisions from Hugging Face. It adds the author's trigger phrase to the edit instruction and uses the input's original RGB dimensions. Sampling uses BF16, 20 steps, true CFG 1, and produces a 768 × 768 image. Sequential offload holds weights in host memory and moves each layer to the MLU for computation.

## Inference

Example input · [castle.jpg](../../../models/qwen_edit_2511_anime/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_anime/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_anime/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/anime.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_anime
```

The evaluator downloads the 50 ImgEdit fixtures from Hugging Face, generates the edits and scores them with ImgEdit Judge on MLU590. The archived normalized scores were 0.598 on MLU590 and 0.574 on A100. The evaluator writes `metrics.json` under `outputs/qwen_edit_2511_anime/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
