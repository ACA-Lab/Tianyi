# T2V Sketch Checkpoint 2500 on MLU590

T2V Sketch Checkpoint 2500 is a text-to-video model with an FP16 3D UNet, text encoder and VAE. It generates 12 frames at 384 × 256 and 4 fps using 30 DDIM steps and guidance 8. Inference runs on one MLU590. The loader downloads the full checkpoint from Hugging Face and uses its trained UNet weights. [Checkpoint](https://huggingface.co/Hmrishav/t2v_sketch-lora/tree/049249c7d851c41036e610317a6e1b902baf771c) · [Sampling settings](../../../models/t2v_sketch_checkpoint/config.json)

```sh
bash tianyi/platforms/MLU_590/t2v_sketch_checkpoint/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/t2v_sketch_checkpoint/sample.mp4
```

VBench scores the shared 15 clips across 16 dimensions on CPU. The archived mean was **0.555168** on MLU590 and **0.581961** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model t2v_sketch_checkpoint
```
