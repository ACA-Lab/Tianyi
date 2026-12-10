# iNaturalist flower image retrieval

Each of the 26 photos is a query. The gallery contains the other 25 photos, with one positive showing the same taxon and 24 negatives. The 13 taxa were selected from a vote-ranked pool of 600 flower observations. All photos, observations and observers are distinct. The fixture lists the original URLs, photographers, licenses and checksums. [Photo credits and selection](photos.jsonl)

```sh
python3 evaluation/inaturalist_images/evaluate.py --model dinov2_large
```

The evaluator downloads the original medium-size JPEGs and compares L2-normalized image embeddings by cosine similarity. It removes the query itself and preserves fixture order for ties. The output includes all 26 positive ranks, the top five matches per query, Recall@1, Recall@5 and mean reciprocal rank. This small selected cohort measures same-taxon retrieval within flowers.

On C500, use the shared image and select a render node. The evaluator writes the same metrics to `outputs/dinov2_large/inaturalist_images_muxic500/metrics.json`. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.inaturalist_images.evaluate_MUXIC500 --model dinov2_large
python3 -m evaluation.inaturalist_images.evaluate_MUXIC500 --model vgg19_block5
python3 -m evaluation.inaturalist_images.evaluate_MUXIC500 --model clip_vision_h
```
