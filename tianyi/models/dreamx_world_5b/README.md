# DreamX-World-5B

The single-A100 launcher uses the author's causal camera pipeline in BF16. It downloads the DreamX checkpoint from Hugging Face and the original Wan 2.2 text encoder, tokenizer and VAE from ModelScope. The archived run used the author's forward camera action at speed 6, four denoising steps, guidance 3.0, and 33 frames at 1280 × 704 and 16 fps. [Author implementation](https://github.com/AMAP-ML/DreamX-World)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/dreamx_world_5b/run.sh --image /workspace/tianyi/models/dreamx_world_5b/bear.jpg --prompt "A bear stands in shallow water" --output /outputs/dreamx.mp4
python3 -m evaluation.vbench_i2v.evaluate --model dreamx_world_5b
```

The archived VBench I2V ten-dimension macro mean was **0.7975556583525796** across 15 frozen pairs. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
