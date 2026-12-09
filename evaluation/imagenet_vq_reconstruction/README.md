# ImageNet VQ reconstruction

```sh
python3 evaluation/imagenet_vq_reconstruction/evaluate.py --model vqgan_imagenet_f16_16384
```

The 1,000-image Hugging Face dataset contains one example per class from ILSVRC 2012 validation. The evaluator selects 100 row indices with Python's `random.Random(42).sample`, sorts them and takes a centered 256 × 256 RGB crop with Pillow Lanczos fitting. Filenames and row indices identify the split. The checkpoint's exact training manifest was unavailable. [Validation repack](https://huggingface.co/datasets/CVPROJ25/imagenet_test_original_subset_1000_balanced/tree/8d68525f083810bd0d66cd106429f83182c33721)

The evaluator saves each input and reconstruction and measures full-image RGB PSNR and SSIM with a uniform 7 × 7 window. It also extracts Clean-FID 0.1.35 clean-mode 2,048-dimensional Inception features on CPU. The polynomial kernel is `(x·y/2048 + 1)³`. The paired KID estimate omits the diagonal in both within-set sums and the cross-set sum, since each reconstruction shares its input with the corresponding reference. The metrics file contains all three scores and mean squared error.

## MetaX C500

Build the [shared C500 image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. This command uses the same model checkpoint, 100-image selection and scoring code as the A100 evaluation.

~~~sh
python3 -m evaluation.imagenet_vq_reconstruction.evaluate_MUXIC500
~~~
