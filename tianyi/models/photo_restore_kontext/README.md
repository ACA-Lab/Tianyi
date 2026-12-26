# FLUX.1 Kontext Photo Restore

The `m001575-author-photo-restoration50-v2` protocol uses the same 50 source images and seeds as ImgEdit50. Each image has a restoration instruction describing the actual scene. Both generation and the adjust-category Judge use this instruction. [Archived instructions](imgedit_instructions.json)

Example input · [bench-blurred.png](bench-blurred.png)

```sh
bash tianyi/models/photo_restore_kontext/run.sh \
  --image /workspace/tianyi/models/photo_restore_kontext/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model photo_restore_kontext
```

The benchmark passes the complete RGB photo to the pipeline and the Judge. The synthetic fading and scratches in the demo are skipped. The BF16 model runs with CPU offload, 20 steps, guidance 3.5, a CUDA seed and fixed 512 × 512 output. The software versions were Diffusers 0.36.0 and Transformers 4.51.3. [Adapter revision](https://huggingface.co/prithivMLmods/Photo-Restore-i2i/tree/27c4224579da0c3e522511a5808bd895b61ff7d3) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Archived run `M001575-edit-225` scored all 50 restoration tasks. Its restoration-task Judge mean was **2.09/5 (0.418)**. One response violated the rubric’s ordering constraint and retained its original score. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
