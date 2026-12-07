# iNaturalist flower image-text retrieval

The 100 research-grade observations show 100 different flowering plant taxa photographed by different observers. The photos were selected from vote-ranked observations and screened for visible flowers. Each photo is paired with a text prompt using its recorded scientific name. The fixture credits each photographer and links the exact JPEG and observation. [Photos and licenses](photos.jsonl)

```sh
python3 evaluation/inaturalist_text/evaluate.py --model clip_vit_l14
```

One A100 scores all 10,000 image-text pairs. Each row retrieves scientific names for an image, and each column retrieves images for a name. The matching pair is on the diagonal. Recall@1 and Recall@5 measure how often that pair appears among the highest-scoring candidates. The evaluator saves the raw logits and both directional scores.

The model's `inaturalist.json` preserves the original prompt template and tie handling. Stable ranking resolves ties by the fixture order. Expected recall gives the positive an equal probability of occupying any position in its tied group.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. CLIP ViT-L/14 uses batches of 16 and stable ranking. LAION CLIP and MetaCLIP use batches of 16, and SigLIP uses batches of eight. These three models use expected recall for tied logits. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model clip_vit_l14
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model laion_clip_h14
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model metaclip_h14
python3 -m evaluation.inaturalist_text.evaluate_MUXIC500 --model siglip_so400m_384
```
