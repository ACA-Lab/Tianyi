# LBM Relighting on MetaX C500

Jasper AI's Latent Bridge Matching model relights a foreground object to
match the background of a composite image. Both platforms use the author's
aspect buckets, BF16 weights, and one sampling step.
[Source and license](https://github.com/gojasper/LBM/tree/cafebc46a9ac16dcc61691d289cc4676b5c75380) ·
[Checkpoint](https://huggingface.co/jasperai/LBM_relighting/tree/9bd5091f1768acac248528738c11c064cdc83b9c)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

Example input · [composite.jpg](../../../models/lbm_relighting/composite.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lbm_relighting/run.sh \
  --image /workspace/tianyi/models/lbm_relighting/composite.jpg --seed 42 \
  --output /outputs/relit.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lbm_relighting
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) scores 50
outputs against the original images and instructions. The model takes only
the image. The normalized Judge score was **0.470** on C500 and **0.464** on A100.
