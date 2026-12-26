# MV-DUSt3R on MetaX C500

MV-DUSt3R reconstructs point maps from eight RGB views of a scene. It expresses the reconstructed points in the first camera's coordinates and saves a confidence map for each view. C500 uses the same MVD checkpoint, FP32 inference and author demo view order as A100. [Model weights](https://huggingface.co/Zhenggang/MV-DUSt3R/tree/7f4ae79613eb487c5b06b73ef14169903286e0ef) · [Author source](https://github.com/facebookresearch/mvdust3r/tree/18872ead676beac7af4a919fd7e02f5d1673c2b5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face.

Example inputs · [kitchen-view-00.jpg](../../../models/mv_dust3r/kitchen-view-00.jpg) · [kitchen-view-01.jpg](../../../models/mv_dust3r/kitchen-view-01.jpg) · [kitchen-view-02.jpg](../../../models/mv_dust3r/kitchen-view-02.jpg) · [kitchen-view-03.jpg](../../../models/mv_dust3r/kitchen-view-03.jpg) · [kitchen-view-04.jpg](../../../models/mv_dust3r/kitchen-view-04.jpg) · [kitchen-view-05.jpg](../../../models/mv_dust3r/kitchen-view-05.jpg) · [kitchen-view-06.jpg](../../../models/mv_dust3r/kitchen-view-06.jpg) · [kitchen-view-07.jpg](../../../models/mv_dust3r/kitchen-view-07.jpg)

```bash
bash tianyi/platforms/MUXI_C500/mv_dust3r/run.sh \
  --images /workspace/tianyi/models/mv_dust3r/kitchen-view-{00..07}.jpg \
  --output /outputs/points.npz
```

## Evaluation

```bash
python3 evaluation/seven_scenes_reference/evaluate_MUXIC500.py --model mv_dust3r
```

The evaluator downloads Chess test sequence 03 from Microsoft 7-Scenes, runs frames 0 through 70 at intervals of ten and scores depth from the first point map. The scale-aligned AbsRel over 43,812 valid pixels was **0.052222** on C500 and **0.052221** on A100. [Evaluation](../../../../evaluation/seven_scenes_reference)
