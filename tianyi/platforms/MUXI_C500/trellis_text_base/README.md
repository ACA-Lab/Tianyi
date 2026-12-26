# TRELLIS Text Base on MetaX C500

TRELLIS Text Base generates a 3D mesh from a text prompt. C500 and A100 use the same model, shared mesh decoders and CLIP text encoder. The C500 runtime uses PyTorch math attention for the FP32 text encoder. [Microsoft checkpoint](https://huggingface.co/microsoft/TRELLIS-text-base/tree/f8e8cf00c40d53dea26b718e49169ce83cf24c67)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run fetches the weights from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/trellis_text_base/run.sh \
    --prompt lamp --output /outputs/lamp.obj
```

This example uses the [checkpoint sampling defaults](../../../models/trellis_text.py) and seed 42.

The [GSO evaluation](../../../../evaluation/gso_trellis_text/README.md)
uses eight steps per stage and seeds 42 and 43 to generate a lamp and a table.
It measures Chamfer-L1 against the reference scans.

```bash
python3 -m evaluation.gso_trellis_text.evaluate_MUXIC500 --model trellis_text_base
```
