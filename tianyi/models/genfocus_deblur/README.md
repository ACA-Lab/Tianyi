# Genfocus deblurNet

Genfocus restores an all-in-focus photograph from one blurred condition image. The K=0 route runs the author's conditional FLUX sampler with the deblurNet adapter on the full BF16 FLUX.1-dev base. It uses 28 steps, guidance 3.5, the input dimensions and the per-image seed. The author code and geometry helper are installed when the A100 image is built. The checkpoint remains subject to its model license. [Genfocus implementation](https://github.com/rayray9999/Genfocus/tree/54752a13a1357d485fc524b77360183886045f76) · [Adapter weights](https://huggingface.co/nycu-cplab/Genfocus-Model/tree/65b5b024b1a429ee1beef5da31113a1ce53266db) · [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Example input · [bench-blurred.png](bench-blurred.png)

```sh
bash tianyi/models/genfocus_deblur/run.sh \
  --image /workspace/tianyi/models/genfocus_deblur/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/result.png
```

Run the full evaluation from the repository root.

## Evaluation

```bash
python3 -m evaluation.commons_deblur.evaluate --model genfocus_deblur
```

M001434 completed all 50 photos in `M001434-edit-05`. The Judge mean was **2.56/5**, or **0.512**. One response violated the dimension ordering instruction and was retained in the mean. [Dataset and evaluation](../../../evaluation/commons_deblur/README.md)
