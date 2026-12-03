# Vec2Face

Generate a portrait from a random 512-dimensional identity vector normalized to length 20. The transformer samples its token mask using the same per-image seed as the CUDA embedding. [Author code](https://github.com/HaiyuWu/Vec2Face/tree/9d9fa8c50bab4562560ff78f4cbb8a738701d616) · [Weights](https://huggingface.co/BooBooWu/Vec2Face/tree/2f27572ba82be5e4df0e9bf84fbd124ba30cec8a)

```sh
bash tianyi/models/vec2face/run.sh --seed 42 --output-dir /outputs/vec2face
python3 evaluation/clean_fid/evaluate.py --model vec2face
```

One A100 generated 100 native 112 × 112 portraits from seeds 42–141. Compared with the 96 Commons portraits, Clean-FID was **222.622681** and polynomial KID was **0.159289**. [Reference portraits](../../../evaluation/commons_portraits/README.md) · [Scoring](../../../evaluation/clean_fid/README.md)
