# TRELLIS Text Large on MetaX C500

TRELLIS Text Large generates a 3D mesh from text using the Large flow model, shared mesh decoders and CLIP text conditioning. It uses the same checkpoint and sampling settings as A100. [Microsoft checkpoint](https://huggingface.co/microsoft/TRELLIS-text-large/tree/4aad9f4a110329a410974d7f41ce5333a9a1fc87)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/trellis_text_large/run.sh \
    --prompt lamp --seed 42 --steps 8 --output /outputs/lamp.obj
```

The [GSO evaluation](../../../../evaluation/gso_trellis_text/README.md) generates a lamp and a table in eight steps per sampling stage and computes Chamfer-L1 against the selected scans.

```bash
python3 -m evaluation.gso_trellis_text.evaluate_MUXIC500 --model trellis_text_large
```
