# OpenLRM Mix-Large 1.1 on MetaX C500

OpenLRM Mix-Large 1.1 turns one image into a colored surface mesh. This checkpoint includes its DINOv2 encoder. The runner shares the A100 FP32 pipeline and extracts the surface on a grid of 384 points per axis. [Checkpoint](https://huggingface.co/zxhezexin/openlrm-mix-large-1.1/tree/43d96c7a206ab2a6be5ff8352e786cce2325da83)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The output is a colored PLY mesh. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [mug.png](../../../models/openlrm_mix_large/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/openlrm_mix_large/run.sh \
  --image /workspace/tianyi/models/openlrm_mix_large/mug.png \
  --output /outputs/tableware.ply
```

The evaluation reconstructs the same masked tableware view on both platforms and compares 20,000 sampled surface points per mesh. The archived normalized symmetric Chamfer distance was 0.016678 on C500 and 0.016627 on A100. [Dataset and scoring](../../../../evaluation/gso_tableware/README.md)

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_mix_large
```
