# One-to-All cartoon subject similarity

```sh
python3 -m evaluation.one_to_all_cartoon.evaluate
```

The benchmark downloads all 12 author reference-image and driving-video pairs. It prepares pose controls from the first 81 source frames and generates 49 frames per pair, using seed 42 plus the zero-based pair position. It crops the pure prediction from the right half of each author composite and encodes it as FFV1 before running VBench I2V's DINO subject-similarity scorer. The 12-pair mean and individual scores are written to `scores.json`.

The score measures reference subject similarity. Several clips in the archived run showed weak motion. The dataset card declares Apache-2.0 and the rights to individual media were unverified. [Author dataset](https://huggingface.co/datasets/MochunniaN1/One-to-All-sub/tree/f26b628808396e659ae3af79fdc3ab43ca1f699c)

## MetaX C500

The evaluator prepares the same 12 cartoon pose controls as A100 and
scores subject similarity on the prediction half of each 49-frame clip.
[Inference setup](../../tianyi/platforms/MUXI_C500/one_to_all_14b/README.md)

```sh
python3 -m evaluation.one_to_all_cartoon.evaluate_MUXIC500
```
