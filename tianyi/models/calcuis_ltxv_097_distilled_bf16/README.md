# Calcuis LTX-Video 0.9.7 Distilled BF16

Animate a reference image with the 13B BF16 GGUF and FP16 T5 encoder. The A100 run exposed four GPUs to ComfyUI and used eight LCM steps, CFG 1 and 24 FPS. Each clip has 49 frames at 768 × 448. [GGUF checkpoint](https://huggingface.co/calcuis/ltxv0.9.7-gguf/tree/bdb1fa3e05fd67d0c25385a65837f43f9a2ab200) · [Workflow](workflow.json)

The public standalone VAE supplies the same 229 BF16 tensors as the VAE extracted for the evaluation. All 2,493,828,324 tensor bytes match the distilled release. ComfyUI selects the same version-2 architecture for the standalone weights. [Standalone VAE](https://huggingface.co/ThePun1sher/ltxv-13b-0.9.7-dev-GGUF/tree/6c1d62ab2f33f8f0dc1fc525153ff73290ffb503) · [Lightricks distilled release](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/calcuis_ltxv_097_distilled_bf16/run.sh --image /workspace/tianyi/models/calcuis_ltxv_097_distilled_bf16/bear.jpg --prompt 'A bear in the water' --seed 42 --output /outputs/calcuis_ltxv_097_distilled_bf16/bear.mp4
```

All 15 archived videos decoded. The mean over 10 VBench I2V dimensions was **0.793244**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model calcuis_ltxv_097_distilled_bf16
```
