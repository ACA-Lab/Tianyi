# Wan2.1 FusionX VACE 14B Q6_K on MLU590

FusionX VACE uses a subject reference and a text prompt to generate a video. The shared image downloads the Q6_K GGUF checkpoint, UMT5 and Wan VAE from Hugging Face. The ComfyUI workflow uses eight UniPC steps, guidance 1, shift 1 and VACE strength 1. The MLU runtime presents contiguous query, key and value tensors to SDPA. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF/tree/ed59e6d6299b5483b99bd4f2352b030f473ff09d) · [Workflow](../../../models/wan21_fusionx_vace_q6_k/workflow.json)

## Inference

From the repository root, place a reference image at `outputs/wan21_fusionx_vace_q6_k/reference.jpg`. The runner encodes the generated WebP frames as an 832 × 480 H.264 MP4 with 49 frames at 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan21_fusionx_vace_q6_k/run.sh \
  --image /outputs/wan21_fusionx_vace_q6_k/reference.jpg \
  --prompt 'A brown bear wades through a river.' \
  --seed 42 --output /outputs/wan21_fusionx_vace_q6_k/sample.mp4
```

## Evaluation

The evaluator downloads the 15 fixed VBench I2V reference images and checks that all 49 frames decode. The archived mean across ten dimensions on this 49-frame subset was **0.869811**. [VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_fusionx_vace_q6_k
```
