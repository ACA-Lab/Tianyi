# SkyReels V2 VACE Q3_K_S on MetaX C500

SkyReels V2 animates a reference image from a text prompt. The workflow
uses 20 UniPC steps and guidance 5 to generate 49 frames at 832 × 480
and 16 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the
[14B VACE Q3_K_S checkpoint](https://huggingface.co/QuantStack/SkyReels-V2-T2V-14B-720P-VACE-GGUF/blob/48b23f98a5cafb33660862e127e736f7b99372a7/SkyReels-V2-T2V-14B-720P-VACE-Q3_K_S.gguf),
[UMT5 text encoder](https://huggingface.co/Comfy-Org/Wan-2.1/blob/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d/split_files/text_encoders/umt5_xxl_fp16.safetensors)
and [Wan VAE](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Wan2_1_VAE_bf16.safetensors) from Hugging Face.

Example input · [bear.jpg](../../../models/skyreels_v2_vace_q3_k_s/bear.jpg)

```bash
bash tianyi/platforms/MUXI_C500/skyreels_v2_vace_q3_k_s/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_vace_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/skyreels_vace/sample.mp4
```

## Evaluation

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the 15 frozen image–prompt pairs and computes the ten-dimension mean.
For the comparison, we encoded the original C500 WebP frames with the A100
run’s H.264 settings (x264, CRF 10). The same CPU scorer gave **0.743135**
on C500 and **0.742829** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_vace_q3_k_s
```
