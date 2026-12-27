# MeshGPT-preview GSO evaluation

The archived evaluation generates a lamp and a table at seeds 42 and 43 and compares them with two matching-category GSO toy scans. GSO provides public scanned geometry for this class-level diagnostic. Each mesh is centered and scaled by its own longest bounding-box dimension, then sampled at 10,000 surface points for symmetric Chamfer-L1. The evaluation uses the archived orientations. [Google Scanned Objects](https://arxiv.org/abs/2204.11918) · [Frozen fixtures](../gso_trellis_text/fixtures.json)

```sh
bash scripts/run_a100.sh a100-cu124-meshgpt-preview \
  python -m evaluation.meshgpt_gso.evaluate
```

The archived mean was **0.15322751242617286**. The references are separate instances of the generated categories, and training overlap is unknown.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The two C500 meshes matched the archived A100 meshes and produced
the same mean Chamfer-L1 of **0.153228**.

```sh
python3 -m evaluation.meshgpt_gso.evaluate_MUXIC500
```

On Ascend 910B, [run the same two fixtures](../../tianyi/platforms/Ascend_910B/meshgpt_preview/). The evaluator downloads both reference meshes from [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/google-scanned-objects).
