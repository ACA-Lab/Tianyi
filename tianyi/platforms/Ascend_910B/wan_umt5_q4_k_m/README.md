# Wan UMT5-XXL Q4_K_M on Ascend 910B

The [GGUF encoder](https://huggingface.co/wangkanai/wan22-qx-encoders-gguf/tree/e16b1c53294307f462d57ccfe6fa86ac46258282/text_encoders) downloads on first use. Each output row is a normalized 4096-dimensional embedding.

```bash
bash tianyi/platforms/Ascend_910B/wan_umt5_q4_k_m/run.sh \
  --text "A boat crosses the lake." "A boat is on the water." --output /outputs/embeddings.npy
```

Measure Spearman correlation on 32 [STS-B validation pairs](https://huggingface.co/datasets/nyu-mll/glue/tree/main/stsb).

```bash
python3 -m evaluation.glue_stsb32.evaluate_ascend910b --model wan_umt5_q4_k_m
```
