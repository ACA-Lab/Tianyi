# Wan UMT5-XXL Q4_K_M

Extract mean-pooled, normalized text-conditioning vectors with the Wan UMT5-XXL GGUF encoder. The launcher uses the existing ComfyUI GGUF runtime on one A100 and downloads the pinned encoder from Hugging Face. [Checkpoint](https://huggingface.co/wangkanai/wan22-qx-encoders-gguf/tree/e16b1c53294307f462d57ccfe6fa86ac46258282/text_encoders)

```bash
GPU_ID=0 tianyi/models/wan_umt5_q4_k_m/run.sh \
  --text "A boat crosses the lake." "A boat is on the water." \
  --output /outputs/embeddings.npy
```

The NumPy file contains one embedding per input in request order. See the [STS-B-32 evaluation](../../../evaluation/glue_stsb32/) for the sentence-similarity protocol.
