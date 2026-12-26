# AnimateDiff SparseCtrl RGB on MetaX C500

AnimateDiff SparseCtrl RGB animates a reference image using a text prompt.
The reference conditions frame zero. C500 and A100 use the same FP16
pipeline, 25 DPM++ steps with Karras sigmas, and guidance 7.5. Each clip
contains 16 frames at 384 × 384 and 10 fps.
[SparseCtrl RGB model card](https://huggingface.co/guoyww/animatediff-sparsectrl-rgb)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads
the base model, SparseCtrl, the motion adapter and the VAE from Hugging Face.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/animatediff_sparsectrl_rgb/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/animatediff_sparsectrl_rgb/run.sh \
  --image /workspace/tianyi/models/animatediff_sparsectrl_rgb/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sparsectrl.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V reference images and scores
the generated clips on the same ten dimensions as A100.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model animatediff_sparsectrl_rgb
```
