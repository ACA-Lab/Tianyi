# TRELLIS Text XLarge

Generate a mesh on one A100. The CUDA 12.4 image contains the original TRELLIS runtime. The model checkpoint, shared image decoders and CLIP text encoder are fetched from Hugging Face. [Model card](https://huggingface.co/microsoft/TRELLIS-text-xlarge) · [GSO evaluation](../../../evaluation/gso_trellis_text/)

```sh
bash scripts/run_a100.sh a100-cu124-trellis-text python -m tianyi.models.trellis_text_xlarge.infer --prompt 'lamp' --output /outputs/lamp.obj
```

The Microsoft and JeffreyXiang index entries resolve to the same Hugging Face checkpoint. Their separate archived GSO2 Chamfer-L1 scores were **0.07578921454912119** (M001269) and **0.07568912497681599** (M000943).
