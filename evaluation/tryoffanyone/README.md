# TryOffAnyone garment extraction

The evaluator downloads 50 [VITON-HD](https://github.com/shadow2496/VITON-HD)
test photographs, their paired product images and the
[author masks](https://huggingface.co/ixarchakos/tryOffAnyone/tree/main).
TryOffAnyone receives the person image and mask. The product image serves
as a reference for the Judge only.

## MetaX C500

Follow the [TryOffAnyone setup](../../tianyi/platforms/MUXI_C500/tryoffanyone/README.md#inference).
Run from the repository root to prepare the inputs, extract each garment
with seeds 42 through 91 and score all 50 results.

```sh
python3 -m evaluation.tryoffanyone.evaluate_MUXIC500 --model tryoffanyone
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit/tree/f8de753484a2b6bd37f135fd20d308b66b09a523/ImgEdit_Judge)
sees the person, mask, paired garment and generated garment in that order.
It rates instruction following, visual naturalness and detail integrity on
a 1–5 scale. The evaluator rounds each three-score mean and the overall
mean to two decimals, then divides by five.

The normalized score was 0.742 on C500 and 0.748 on A100. Both means
include every sample, including eight score-order warnings on C500 and
nine on A100. See `outputs/tryoffanyone/tryoffanyone50_muxic500/` for
the generated images and Judge responses.
