# XLabs FLUX Text Encoder on MLU590

XLabs' [T5-v1.1-XXL checkpoint](https://huggingface.co/XLabs-AI/xflux_text_encoders/tree/5ce032c6b9bfe31a4ffb220c8afa147e8de6acea) is a text encoder for FLUX. The runner downloads the weights from Hugging Face, runs the encoder in BF16 on MLU, and writes one mean-pooled, L2-normalized embedding per input text.

```sh
bash tianyi/platforms/MLU_590/xlabs_xflux_text_encoders/run.sh \
    --text 'A cat on a sofa' --output /outputs/embedding.npy
```

```sh
python3 evaluation/glue_stsb100/evaluate_MLU590.py --model xlabs_xflux_text_encoders
```

The [STS-B evaluation](../../../../evaluation/glue_stsb100/) uses 100 sentence pairs sampled from the public GLUE development split. It compares each pair's cosine similarity with its label and reports Spearman and Pearson correlation.
