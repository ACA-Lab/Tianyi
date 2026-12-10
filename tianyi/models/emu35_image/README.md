# Emu3.5-Image

The X2I editor uses three 40 GB A100s in the shared CUDA 12.4 image. The
language model runs in BF16 across the three cards, with the original FP32
vision tokenizer on the first card. The launcher downloads the author code
and checkpoints on demand.

Example input · [castle.jpg](castle.jpg)

```bash
GPU_ID=0,1,2 bash tianyi/models/emu35_image/run.sh \
    --image /workspace/tianyi/models/emu35_image/castle.jpg --prompt "Turn this scene into a watercolor" \
    --output outputs/edited.png
python3 -m evaluation.imgedit.evaluate --model emu35_image
```

The archived ImgEdit50 run produced 50 images and scored **3.89 / 5 = 0.778**.

[Author code](https://github.com/baaivision/Emu3.5/tree/8fcf1da48f9c5252fe0a0b8dc842e07b6efcd745) · [Model](https://huggingface.co/BAAI/Emu3.5-Image) · [Vision tokenizer](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer) · [Evaluation](../../../evaluation/imgedit/README.md)
