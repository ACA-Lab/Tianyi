# PMRF face restoration

The benchmark downloads 50 [Wikimedia Commons portraits](../commons_portraits/README.md) and applies the [PMRF authors’ degradation pipeline](https://github.com/ohayonguy/PMRF/tree/b6f16a41af45646a6a726f4fd55459b382594633). Each 512 × 512 input uses the crop and degradation seed in [samples.json](samples.json). Restoration uses seeds 42 through 91.

The [ImgEdit Judge](../imgedit/README.md) compares each restored image with its degraded input and scores the result against the restoration instruction. Only the Judge receives the instruction. The reported score is the mean across all 50 portraits divided by five.

## MetaX C500

Build the [shared image](../../tianyi/platforms/MUXI_C500/pmrf/README.md) and set `MUXI_RENDER_DEVICE` to your assigned card. Run from the repository root.

```sh
python3 -m evaluation.pmrf_faces.evaluate_MUXIC500 --model pmrf
```

The command saves the inputs, restored portraits, Judge responses and metrics in `outputs/pmrf/pmrf_faces50_muxic500/`.

## A100

```sh
python3 -m evaluation.pmrf_faces.evaluate --model pmrf
```
