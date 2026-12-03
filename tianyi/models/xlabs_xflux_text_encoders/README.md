# XLabs FLUX Text Encoder

Run the [XLabs T5-v1.1-XXL text encoder](https://huggingface.co/XLabs-AI/xflux_text_encoders) with CPU BF16 inside the shared CUDA 12.4 image. This is the encoder component used for FLUX text conditioning.

```bash
bash tianyi/models/xlabs_xflux_text_encoders/run.sh --text "A cat on a sofa" --output outputs/xlabs_xflux_text_encoders/embedding.npy
```

See [STS-B 100-pair evaluation](../../../evaluation/glue_stsb100/) for the archived sentence similarity probe.
