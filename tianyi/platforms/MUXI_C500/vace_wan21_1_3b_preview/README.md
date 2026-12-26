# VACE-Wan2.1-1.3B-Preview on MetaX C500

VACE Preview animates a subject reference image from a text prompt. C500 shares the A100 inference entry point and uses the same UniPC sampler, 50 steps, shift 16, guidance 5, and 81 frames at 480 × 832 and 16 fps. Both keep the transformer and VAE weights in FP32 and use BF16 for UMT5 and denoising autocast. [VACE Preview weights](https://huggingface.co/ali-vilab/VACE-Wan2.1-1.3B-Preview/tree/c76cda849bfb74d563b95f3db039421e9df2a570)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the checkpoint to the Hugging Face cache. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/vace_wan21_1_3b_preview/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vace_wan21_1_3b_preview/run.sh \
  --image /workspace/tianyi/models/vace_wan21_1_3b_preview/bear.jpg \
  --prompt 'a brown bear catching a fish' \
  --seed 42 --output /outputs/sample.mp4
```

## Evaluation

The VBench-I2V evaluation uses the same 15 subject, background, and camera prompts and reports the mean over ten dimensions. With the same video encoder and scorer, C500 scored **0.7429** and A100 scored **0.7546**. [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vace_wan21_1_3b_preview
```
