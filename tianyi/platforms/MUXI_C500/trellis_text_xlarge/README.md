# TRELLIS Text XLarge on MetaX C500

TRELLIS Text XLarge generates a 3D mesh from text using the XLarge flow model, shared mesh decoders and CLIP text conditioning. C500 and A100 use the same checkpoint and sampling settings. [Microsoft checkpoint](https://huggingface.co/microsoft/TRELLIS-text-xlarge/tree/e0b00432b8e3a8ecee0df806ab1df9f7281f2be4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/trellis_text_xlarge/run.sh \
    --prompt lamp --seed 42 --steps 8 --output /outputs/lamp.obj
```

The [GSO evaluation](../../../../evaluation/gso_trellis_text/README.md) generates a lamp and a table and measures Chamfer-L1 against public scans from the same categories.

```bash
python3 -m evaluation.gso_trellis_text.evaluate_MUXIC500 --model trellis_text_xlarge
```
