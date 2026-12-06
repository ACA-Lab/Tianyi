# EuroSAT 10-nearest-neighbor accuracy

For each of the ten land-cover classes, order the original JPEG paths by a seeded SHA-256 sort. Use the first ten as support and the next ten as queries. Within each role, retain label order and then filename order. [EuroSAT RGB v2](https://zenodo.org/records/7711810)

If Zenodo is unavailable, the evaluator uses the original JPEGs from the [Hugging Face mirror](https://huggingface.co/datasets/timm/eurosat-rgb/tree/b4e28552cd5f3932b6abc37eb20d3e84901ad728).

Five A100 workers each encode the 100 support images and a contiguous group of 20 queries, in batches of 16. Set `GPU_ID` to five comma-separated device IDs to override the default 0–4. For each query, rank the normalized CLS features by cosine similarity. The most frequent class in the first ten neighbors wins. Ties use the sum of neighbor similarities, then the lower class index. The evaluator writes the neighbors and prediction for every query, top-1 accuracy and per-class accuracy.
