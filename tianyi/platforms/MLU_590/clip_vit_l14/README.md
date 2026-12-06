# CLIP ViT-L/14 on MLU590

CLIP assigns a similarity score to each image-text pair. The MLU590 runner loads the OpenAI checkpoint in FP32 and scores up to 16 images at a time against the full text list. [Checkpoint](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

## Inference

Put the image in `outputs/` and run from the repository root with the shared MLU590 image. The first run downloads the model from Hugging Face. The command prints one logit per candidate text.

```sh
bash tianyi/platforms/MLU_590/clip_vit_l14/run.sh \
  --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

## Evaluation

The evaluator downloads the 100 credited iNaturalist photos and ranks the corresponding scientific names. It computes Recall@1 and Recall@5 in both directions, resolving ties in fixture order. The archived MLU590 image-to-text Recall@1 was **0.45**. [Dataset and protocol](../../../../evaluation/inaturalist_text/README.md)

```sh
python3 evaluation/inaturalist_text/evaluate_MLU590.py --model clip_vit_l14
```

The full similarity matrix and `metrics.json` go to `outputs/clip_vit_l14/inaturalist_text-mlu590/`.
