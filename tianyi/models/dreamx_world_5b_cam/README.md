# DreamX-World-5B-Cam

The launcher runs the author's ProPE camera pipeline in BF16 on one A100 with model CPU offload. It downloads the checkpoint from Hugging Face and the Wan 2.2 encoder, tokenizer and VAE from ModelScope. The archived setup used 20 FlowMatch steps, guidance 3.0, camera action `wk` at speed 6 and 33 frames at 640 × 352 and 16 fps. [Author implementation](https://github.com/AMAP-ML/DreamX-World)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/dreamx_world_5b_cam/run.sh --image /workspace/tianyi/models/dreamx_world_5b_cam/source.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/dreamx-cam.mp4
python3 -m evaluation.vbench_i2v.evaluate --model dreamx_world_5b_cam
```

The archived VBench I2V score was **0.7791594333929429** across 15 frozen image and prompt pairs. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
