# Photo Restore Kontext on MetaX C500

Photo Restore uses a FLUX.1 Kontext adapter to repair scratches and restore color in old photographs.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/prithivMLmods/Photo-Restore-i2i) from Hugging Face.

Example input · [bench-blurred.png](../../../models/photo_restore_kontext/bench-blurred.png)

```sh
bash tianyi/platforms/MUXI_C500/photo_restore_kontext/run.sh \
  --image /workspace/tianyi/models/photo_restore_kontext/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/result.png
```

The pipeline reads the full RGB photo without adding artificial damage.
It produces a 512×512 image with 20 BF16 steps and guidance 3.5. Large
images use attention blocks of 1,024 query rows to limit memory use.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) compares 50 outputs with the original photos and their editing instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model photo_restore_kontext
```
