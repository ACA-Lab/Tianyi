# Serega Image 1 Mini

Unconditional DCGAN generation at 64×64 on one A100. [Model repository](https://huggingface.co/JuicesAI/serega-image-1-mini)

```bash
tianyi/models/serega_image_1_mini/run.sh --seed 42
```

The launcher requests the pinned checkpoint from Hugging Face, where anonymous access currently returns HTTP 401. To use the exact archived checkpoint, place `model_source/serega-image-1-mini.pt` from the `M000971-serega-geneval100-20261108` archive under the repository and pass `--checkpoint /workspace/path/to/serega-image-1-mini.pt`.

[Distribution evaluation](../../../evaluation/serega_distribution/)
