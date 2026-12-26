# SkyReels V2 VACE Q3_K_S on MLU590

The [VACE workflow](../../../models/skyreels_v2_vace_q3_k_s/workflow.json)
uses a reference image and a prompt to guide the quantized 14B video model.
It runs 20 UniPC steps with the simple schedule, CFG 5 and shift 5. The output
is an H.264 MP4 with 49 frames at 832 × 480 and 16 fps.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository
root. The first run downloads the [Q3_K_S weights](https://huggingface.co/QuantStack/SkyReels-V2-T2V-14B-720P-VACE-GGUF/tree/48b23f98a5cafb33660862e127e736f7b99372a7),
UMT5 and the Wan VAE from Hugging Face.

Example input · [bear.jpg](../../../models/skyreels_v2_vace_q3_k_s/bear.jpg)

```bash
tianyi/platforms/MLU_590/skyreels_v2_vace_q3_k_s/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_vace_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/skyreels_v2_vace_q3_k_s/sample.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 videos
with the same images, prompts and seeds (42–56) as A100. The mean over ten
dimensions was **0.743477** on MLU590 and **0.742861** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model skyreels_v2_vace_q3_k_s
```
