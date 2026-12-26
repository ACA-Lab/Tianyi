# MeshGPT-preview on MetaX C500

MeshGPT-preview generates a low-poly OBJ from a category prompt. Both launchers
use the published MeshGPT and BGE weights, greedy decoding, and a 1,500-token
limit. [MeshGPT checkpoint](https://huggingface.co/MarcusLoren/MeshGPT-preview/tree/9946fdecfc29fbe58d82f75696e73b5a9969a9e4)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
card's render node.

```sh
bash tianyi/platforms/MUXI_C500/meshgpt_preview/run.sh \
  --prompt lamp --seed 42 --output /outputs/lamp.obj
```

The evaluation generates a lamp and a table with seeds 42 and 43, then scores
Chamfer-L1 against two Google Scanned Objects meshes from the same categories.
[Evaluation](../../../../evaluation/meshgpt_gso/README.md)

```sh
python3 -m evaluation.meshgpt_gso.evaluate_MUXIC500
```
