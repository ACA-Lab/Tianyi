# TRELLIS Text XL on MLU590

[TRELLIS Text XL](https://huggingface.co/microsoft/TRELLIS-text-xlarge/tree/e0b00432b8e3a8ecee0df806ab1df9f7281f2be4)
generates a 3D mesh from a text prompt. A100 and MLU590 use the same
[Microsoft checkpoint](../../../models/trellis_text_xlarge/config.json).

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run
from the repository root. The first run downloads the checkpoint, decoders and
CLIP text encoder from Hugging Face. Both sampling stages use the model default
of 25 steps. Set `--steps` to override both.

```sh
tianyi/platforms/MLU_590/trellis_text_xlarge/run.sh \
  --prompt "lamp" --seed 42 --output /outputs/lamp.obj
```

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_trellis_text/) uses 8 steps
per stage on both platforms. It generates a lamp and a table with seeds 42
and 43, then computes Chamfer-L1 against the two public scans. Lower is better.

```sh
python3 evaluation/gso_trellis_text/evaluate_MLU590.py --model trellis_text_xlarge
```

Meshes and scores go to `outputs/trellis_text_xlarge/gso-mlu590/`.
