# NGA Open Access paintings

```bash
python -m evaluation.clean_fid.evaluate --model stylegan2_omniart
```

On MetaX C500, use the shared C500 image, set `MUXI_RENDER_DEVICE` to the
allocated render node, and run from the repository root.

```bash
python -m evaluation.nga_omniart.evaluate_MUXIC500
```

The C500 evaluator writes `metrics.json` to
`outputs/stylegan2_omniart/nga_omniart_muxic500`. Use `--score-only` to score
the 100 PNGs already present under that directory's `generated/` subdirectory.

The evaluation compares 100 generated works (seeds 42–141) with 100 primary
open-access paintings from the National Gallery of Art. Reference images are
fitted to a white 256 × 256 canvas. Torchvision's ImageNet Inception-v3 pool
features feed FID and cubic KID. KID uses 100 subsets of 50 images.
[Collection data and license](https://github.com/NationalGalleryOfArt/opendata/tree/1e62f2b48a1d29f1e25dd04c7c8d4b0eefcad64a)

The scores describe this cross-collection sample. The OmniArt training
image list is unavailable.

## MLU590

```bash
python3 evaluation/nga_omniart/evaluate_MLU590.py --model stylegan2_omniart
```

Generation and Inception feature extraction use the shared MLU590 image.
