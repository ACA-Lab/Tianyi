# Qwen-Image-Layered Q6_K

Separate a photograph into two RGBA layers on one A100. The loader
dequantizes the Unsloth GGUF to native BF16 shards and runs the Diffusers
pipeline with sequential CPU offload, 50 steps and CFG 4. During loading the
Hugging Face cache holds about 40 GB of temporary BF16 shards in addition to
the downloaded weights. [Checkpoint](https://huggingface.co/unsloth/Qwen-Image-Layered-GGUF/tree/c83e10072f369c67db4a88c71ee63871b6b4ad90)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_layered_q6_k/run.sh --image /workspace/tianyi/models/qwen_image_layered_q6_k/castle.jpg \
  --seed 42 --output-dir /outputs/layers
```

[ISS075 reconstruction evaluation](../../../evaluation/iss075_qwen_q6_k/)
