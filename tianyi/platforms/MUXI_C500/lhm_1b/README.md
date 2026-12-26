# LHM-1B on MetaX C500

LHM reconstructs a 40,000-splat human avatar from a single image. This entry uses the author’s native 1B checkpoint and the same reconstruction settings as A100. C500 splits the attention queries into groups of 1,024 and uses the full key and value sequence for each group. [Model release](https://huggingface.co/3DAIGC/LHM/tree/5730e2d4559091657c3cd3fe248ced49efb1607f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. Follow the [license and prior-file instructions](../../../models/lhm_priors.md) before preparing the assets. The preparation script downloads the author’s priors into the mounted cache.

Example input · [full-person.jpg](../../../models/lhm_1b/full-person.jpg)

```bash
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lhm/deps \
  bash scripts/run_muxic500.sh --cpu --bash -c \
  'LHM_SOURCE=/hf/tianyi/lhm/LHM bash scripts/prepare_lhm.sh'
bash tianyi/platforms/MUXI_C500/lhm_1b/run.sh \
  --image /workspace/tianyi/models/lhm_1b/full-person.jpg --seed 42 \
  --output /outputs/avatar.ply
```

The [HSRD evaluation](../../../../evaluation/hsrd_appearance/README.md) downloads the reference scans, renders four views and compares the front render with a scan of the same person in a different pose.

```bash
python3 -m evaluation.hsrd_appearance.evaluate_MUXIC500
```
