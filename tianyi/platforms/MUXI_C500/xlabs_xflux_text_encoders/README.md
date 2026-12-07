# XLabs FLUX Text Encoder on MetaX C500

This T5-v1.1-XXL encoder provides text conditioning for FLUX. It runs in BF16 and saves a normalized mean of the unmasked token embeddings for each input. [Hugging Face checkpoint](https://huggingface.co/XLabs-AI/xflux_text_encoders/tree/5ce032c6b9bfe31a4ffb220c8afa147e8de6acea)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/xlabs_xflux_text_encoders/run.sh --text 'A cat on a sofa' --output /outputs/embedding.npy
```

The STS-B evaluation compares the cosine similarity of each of 100 sentence pairs with its human rating. The A100 host reference ran in BF16 on CPU and scored 0.6774155 Spearman. C500 ran in BF16 on the accelerator and scored 0.6756074. [Dataset and evaluation](../../../../evaluation/glue_stsb100/README.md)

```sh
python3 -m evaluation.glue_stsb100.evaluate_MUXIC500 --model xlabs_xflux_text_encoders
```
