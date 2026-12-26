# VGGSfM camera poses on CO3D

Both runners use the same 50 scenes from the [CO3D test split](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9).
The first run downloads the images and camera annotations. The model is seeded
once with 417 and processes scenes in sorted order.

For each scene with all eight views registered, the scorer compares the 28
unordered camera pairs. It reports the mean pose AUC at 30° across complete
scenes and lists incomplete scenes separately in `metrics.json`.

## A100

```sh
python3 -m evaluation.co3d_vggsfm.evaluate --model vggsfm
```

## MetaX C500

Follow the [VGGSfM setup](../../tianyi/platforms/MUXI_C500/vggsfm/README.md#inference).
Run from the repository root. The default output directory is
`outputs/vggsfm_muxic500/`.

```sh
python3 -m evaluation.co3d_vggsfm.evaluate_MUXIC500 --model vggsfm
```
