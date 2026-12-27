# Vec2Face on Ascend 910B

The runner downloads the [Vec2Face generator](https://huggingface.co/BooBooWu/Vec2Face). Each seed produces one 112 × 112 portrait.

```sh
bash tianyi/platforms/Ascend_910B/vec2face/run.sh --seed 42 --output-dir /outputs/portraits
```

[Compare 100 generated portraits with 96 Commons photos](../../../../evaluation/commons_portraits/) using FID and KID.

```sh
python3 -m evaluation.clean_fid.evaluate_ascend910b --model vec2face
```
