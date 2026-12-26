# FLUX.1-dev Edit v0 on MLU590

This model edits a photo from a text instruction. It uses the source
image as the control input. Diffusers rounds the output dimensions down
to multiples of 16 on both platforms. The MLU runner
matches T5's BF16 rounding order and splits long VAE attention queries
to reduce peak memory.

## Inference

Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and sign in to Hugging Face. The runner downloads the base components and
[edit transformer](https://huggingface.co/sayakpaul/FLUX.1-dev-edit-v0/tree/13c5c2885f8fbe1b4943a1f7d3b9f78f5a06594c).

Example input · [castle.jpg](../../../models/flux_dev_edit_v0/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux_dev_edit_v0/run.sh \
  --image /workspace/tianyi/models/flux_dev_edit_v0/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/flux_dev_edit_v0/clay.png
```

Both platforms use [50 steps, guidance 30 and a 512-token limit](../../../models/flux_dev_edit_v0/config.json).
The CPU generates the noise and holds inactive components. The active
component runs on the MLU.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux_dev_edit_v0
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50 edits
with seeds 42–91. The mean was **2.47/5 (0.494)** on MLU590 and **2.60/5
(0.520)** on A100, a relative difference of 5%.
