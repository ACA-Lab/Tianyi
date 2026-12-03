# Pig Encoder

[calcuis/pig-encoder](https://huggingface.co/calcuis/pig-encoder) is a T5 text encoder for diffusion conditioning. The launcher uses the Q4_0 GGUF weights and the author's SD3 loader, then averages the returned token embeddings.

```bash
bash tianyi/models/pig_encoder/run.sh --text "A horse standing in a field" --output outputs/pig_encoder/embedding.npy
```

See [GLUE STS-B evaluation](../../../evaluation/glue_stsb/) for the archived sentence similarity protocol.
