# FLUX.2 dev 4-bit editing on MetaX C500

FLUX.2 dev edits a reference image from a text instruction. The C500 runner reads the [prequantized NF4 checkpoint](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) and unpacks each linear layer for BF16 computation. It uses model CPU offload and the [A100 sampling settings](../../../models/flux2_dev_bnb_4bit_edit/config.json).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) to compile the MACA kernel. Set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/flux2_dev_bnb_4bit_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_dev_bnb_4bit_edit/run.sh \
  --image /workspace/tianyi/models/flux2_dev_bnb_4bit_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 RGB references at their original size. Each edit requests a 1024 × 1024 image with 50 steps, guidance 4 and a CPU seed from 42 to 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev_bnb_4bit_edit
```
