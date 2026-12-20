# ImageNet validation sample

```bash
python -m evaluation.clean_fid.evaluate --model pixnerd_xl_p16
```

The evaluation uses one generated image and one validation JPEG per class
for classes 0, 10, …, 990. Labels are paired with seeds 42–141. The reference
JPEG is the lexicographically first source path for each class in the
pinned 256-pixel validation split. CPU Clean-FID 0.1.35 scores the 100 pairs.
[Reference dataset](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/tree/1bd0400450249a7fe90c0aece37d0d03e7ea956a)

The scores describe this small class-stratified sample. KID's 100 subsets
each use the same 100 images.

## JiT-B FD-SIM

```bash
python -m evaluation.imagenet100.evaluate
```

Use `--checkpoint /workspace/path/to/checkpoint.pth` to evaluate an archived
copy of the checkpoint, or `--score-only` to score a complete existing
`generated/` folder under the output directory.

The archived A100 run produced FID 172.4447169245546 and KID
0.0031168800702336906. The evaluation writes both metrics to
`outputs/jit_b_fd_sim_eval/metrics.json`.

### JiT-B FD-SIM on C500

Follow the [C500 inference setup](../../tianyi/platforms/MUXI_C500/jit_b_fd_sim/README.md#inference).
For a local checkpoint in `outputs/checkpoint.pth`, add
`--checkpoint /workspace/outputs/checkpoint.pth`. The evaluator writes
`outputs/jit_b_fd_sim/muxic500/metrics.json`. The archived C500 run produced
FID 171.58728 and KID 0.00326982.

~~~sh
python3 -m evaluation.imagenet100.evaluate_MUXIC500 --model jit_b_fd_sim
~~~

## PixNerd XL/16 on C500

Set `MUXI_RENDER_DEVICE` and run the same 100 classes and seeds with the shared image. CPU Clean-FID writes `metrics.json` under `outputs/pixnerd_xl_p16/muxic500`. Use `--score-only` to score an existing `generated/` directory. [C500 inference](../../tianyi/platforms/MUXI_C500/pixnerd_xl_p16/README.md)

```sh
python3 -m evaluation.imagenet100.evaluate_MUXIC500
```
