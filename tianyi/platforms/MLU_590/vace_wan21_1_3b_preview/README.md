# VACE-Wan2.1-1.3B-Preview on MLU590

VACE Preview animates a subject from a reference image and a text prompt. This port uses the original WanVace model and the A100 recipe for one reference image. It generates 81 frames at 480 × 832 and 16 fps with 50 UniPC steps, shift 16, and guidance 5. The transformer and VAE retain FP32 weights, and denoising uses BF16 autocast. The runner downloads the pinned checkpoint from [Hugging Face](https://huggingface.co/ali-vilab/VACE-Wan2.1-1.3B-Preview/tree/c76cda849bfb74d563b95f3db039421e9df2a570).

Example input · [bear.jpg](../../../models/vace_wan21_1_3b_preview/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/vace_wan21_1_3b_preview/run.sh \
  --image /workspace/tianyi/models/vace_wan21_1_3b_preview/bear.jpg \
  --prompt 'a brown bear catching a fish' \
  --seed 42 --output /outputs/sample.mp4
```

The shared VBench-I2V evaluator prepares 15 reference images and scores ten dimensions. The archived means were 0.744796 on MLU590 and 0.754664 on A100. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model vace_wan21_1_3b_preview
```
