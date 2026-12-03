# Calcuis Fast HunyuanVideo Q4_0

Generate 73 frames at 512 × 512 and 24 fps. The graph applies the HyVid LoRA at strength 1 to the Q4_0 Fast HunyuanVideo transformer. It uses 20 Euler steps, guidance 6 and tiled VAE decoding. The saved WebP animation is decoded to RGB before H.264 encoding. [Published weights](https://huggingface.co/calcuis/hyvid/tree/5992445a73f07758e04c81fa6a2403ec0754de54) · [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/calcuis_hyvid_fast_q4_0/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_hyvid_fast_q4_0/sample.mp4
```

All 15 frozen videos decoded. The mean across 16 VBench dimensions was **0.662052**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model calcuis_hyvid_fast_q4_0
```
