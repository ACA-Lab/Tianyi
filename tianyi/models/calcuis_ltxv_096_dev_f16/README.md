# Calcuis LTXV 0.9.6 Dev F16

Generate 65 frames at 512 × 512 and 24 fps. The graph loads the F16 GGUF diffusion model, the FP16 T5 encoder and the Pig video VAE. It uses 30 sampling steps and CFG 3. The scorer receives an H.264 clip assembled from the decoded PNG frames. [Published weights](https://huggingface.co/calcuis/ltxv0.9.6-gguf/tree/9692cc60d9cd6cf5986bf1d5a7eb1acc5856da81) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/calcuis_ltxv_096_dev_f16/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_ltxv_096_dev_f16/sample.mp4
```

All 15 frozen videos decoded. The mean across 16 VBench dimensions was **0.556349**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model calcuis_ltxv_096_dev_f16
```
