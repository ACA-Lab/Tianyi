# Cosmos3 Super Text2Image

Run the BF16 [Cosmos3 checkpoint](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image/tree/6d029507a7b5e0c35642aa48d24d043e379c6bcd) on one A100 using the CUDA 12.4 image. The launcher downloads the model and its guardrail weights from Hugging Face. Transformer blocks and the VAE are offloaded to host memory.

```bash
GPU_ID=0 tianyi/models/cosmos3_super_t2i/run.sh \
    --prompt "A ceramic vase on a wooden table" --seed 42 --output outputs/cosmos3.png
```

See the [shared GenEval protocol](../../../evaluation/cosmos3_geneval/) for the 99 prompts and their original seeds.
