# Wan UMT5-XXL Q4_K_M on MLU590

UMT5-XXL encodes prompts for Wan video models. This runner downloads the pinned [Q4_K_M GGUF checkpoint](https://huggingface.co/wangkanai/wan22-qx-encoders-gguf/tree/e16b1c53294307f462d57ccfe6fa86ac46258282/text_encoders) from Hugging Face and uses the ComfyUI GGUF loader. The NumPy output contains one mean-pooled and normalized embedding per input text.

```sh
bash tianyi/platforms/MLU_590/wan_umt5_q4_k_m/run.sh \
    --text 'A boat crosses the lake.' 'A boat is on the water.' \
    --output /outputs/embeddings.npy
```

```sh
python3 evaluation/glue_stsb32/evaluate_MLU590.py --model wan_umt5_q4_k_m
```

The [STS-B evaluation](../../../../evaluation/glue_stsb32/) uses the same 32 sentence pairs and Spearman correlation as A100.
