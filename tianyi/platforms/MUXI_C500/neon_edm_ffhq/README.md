# Neon EDM FFHQ on MetaX C500

Neon EDM generates 64 × 64 faces from random noise. The C500 runner uses the
author's EDM sampler and downloads the [FFHQ checkpoint](https://huggingface.co/sinaalemohammad/Neon/tree/06b492b47479d1161a9464d2985a27602ed803c8)
from Hugging Face. Both platforms use 40 sampling steps and evaluate in batches of eight.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render
node. Run from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/neon_edm_ffhq/run.sh \
  --seed 42 --output-dir /outputs/neon_edm_ffhq
```

## Evaluation

```sh
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model neon_edm_ffhq
```

The [portrait evaluation](../../../../evaluation/commons_event_portraits/README.md)
compares 63 generated faces with 63 Wikimedia portrait crops using Clean-FID
and KID.
