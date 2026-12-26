# Wan2.2 T2V A14B Q3_K_S on MLU590

This ComfyUI workflow uses Q3_K_S versions of the Wan2.2 high- and low-noise experts. Each expert runs 20 UniPC steps with CFG 5 and shift 5. On MLU590, the sampler splits long self-attention queries into blocks of 1024. The shared image downloads the weights from Hugging Face. [Weights](https://huggingface.co/bullerwins/Wan2.2-T2V-A14B-GGUF/tree/f021e94acfde37bc70bf7b27295b0fa5c1f8e270) · [Workflow](../../../models/wan22_t2v_a14b_q3_k_s/workflow.json)

## Inference

Run from the repository root. The workflow requests 832 × 480 at the latent node. The VAE decodes 416 × 240 frames, and FFmpeg writes them at that size as an 81-frame MP4 at 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan22_t2v_a14b_q3_k_s/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/wan22_t2v_a14b_q3_k_s/sample.mp4
```

## Evaluation

The evaluator uses the 15 fixed VBench prompts. It scores three CLIP dimensions on MLU and the other 13 on CPU in the shared image. The archived mean was **0.678224**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_t2v_a14b_q3_k_s
```
