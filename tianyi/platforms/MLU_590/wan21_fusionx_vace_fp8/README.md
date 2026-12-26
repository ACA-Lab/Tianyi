# Wan2.1 FusionX VACE FP8 on MLU590

Wan2.1 FusionX VACE turns a reference image and a prompt into a short video.
The [A100 workflow](../../../models/wan21_fusionx_vace_fp8/workflow.json)
runs 20 UniPC steps with the simple schedule, CFG 5 and shift 5. VACE requests
49 frames. Decoding the full sequence keeps four extra frames from the
reference image, giving 53 frames at 832 × 480 and 16 fps.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository
root. The first run downloads the [FP8 checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE/tree/600d23880cccace571c9f8d03bb884c3066890ea), UMT5 text
encoder and Wan VAE from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_fusionx_vace_fp8/bear.jpg)

```bash
tianyi/platforms/MLU_590/wan21_fusionx_vace_fp8/run.sh \
  --image /workspace/tianyi/models/wan21_fusionx_vace_fp8/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_fusionx_vace_fp8.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15
image and prompt pairs as A100, with seeds 42–56. The mean over 10 dimensions
was **0.861534** on MLU590 and **0.880668** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_fusionx_vace_fp8
```
