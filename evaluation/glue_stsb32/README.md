# GLUE STS-B-32

This exploratory semantic-similarity test uses 32 labeled sentence pairs from the first 100 rows of the Semantic Textual Similarity Benchmark validation split in GLUE. Python’s seeded sampler selects the pairs with seed 42, then the launcher preserves their source order. [Frozen GLUE export](https://huggingface.co/datasets/nyu-mll/glue/tree/fd35e7e79d2265b75ed4ffcdeaf5bd3023e306f2/stsb/validation)

```bash
scripts/run_a100.sh a100-cu124-parquet19-cpu python -m evaluation.glue_stsb32.evaluate prepare --work-dir /outputs/wan_stsb32
GPU_ID=0 tianyi/models/wan_umt5_q4_k_m/run.sh \
  --requests /outputs/wan_stsb32/requests.json \
  --output /outputs/wan_stsb32/embeddings.npy
scripts/run_a100.sh a100-cu124-parquet19-cpu python -m evaluation.glue_stsb32.evaluate score --work-dir /outputs/wan_stsb32
```

The scorer writes each pair’s cosine similarity and reports Spearman rank correlation against human similarity judgments. The archived Q4_K_M score was **0.3863461824**. This evaluates text embeddings on a small subset. Training overlap is unknown.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 command downloads the same GLUE split, encodes the same sentence pairs and calls the shared scorer.

```sh
python3 -m evaluation.glue_stsb32.evaluate_MUXIC500 --model wan_umt5_q4_k_m
```

Results are written to `outputs/wan_umt5_q4_k_m/glue_stsb32_muxic500/`. [C500 inference](../../tianyi/platforms/MUXI_C500/wan_umt5_q4_k_m/README.md)
