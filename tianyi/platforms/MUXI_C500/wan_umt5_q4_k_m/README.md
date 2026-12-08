# Wan UMT5-XXL Q4_K_M on MetaX C500

This Wan text encoder returns a mean-pooled, L2-normalized conditioning vector for each sentence. The launcher downloads the pinned Q4_K_M GGUF checkpoint and loads it through the same ComfyUI 0.37 and GGUF node used on A100. [Checkpoint](https://huggingface.co/wangkanai/wan22-qx-encoders-gguf/tree/e16b1c53294307f462d57ccfe6fa86ac46258282/text_encoders) · [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/wan_umt5_q4_k_m/run.sh \
  --text "A boat crosses the lake." "A boat is on the water." \
  --output /outputs/embeddings.npy
```

The [GLUE STS-B-32 evaluation](../../../../evaluation/glue_stsb32/README.md) scores the 32 reference sentence pairs by cosine similarity and reports Spearman correlation with the human labels.

```sh
python3 -m evaluation.glue_stsb32.evaluate_MUXIC500 --model wan_umt5_q4_k_m
```
