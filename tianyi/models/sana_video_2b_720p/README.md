# SANA-Video 2B 720p

The transformer, Gemma 2 encoder and LTX-2 VAE use BF16. The archived evaluation distributed the prompts across three A100 GPUs. Each GPU ran an independent pipeline with model CPU offload and VAE tiling. The evaluation used 50 steps, guidance 6 and 1280 × 704 video at 16 fps. [Checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_720p_diffusers/tree/82de0b2398cd16435d3f6621778f9e89ffa096cb)

```sh
bash tianyi/models/sana_video_2b_720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana_video_2b_720p/sample.mp4
```

Run `M000569-b1-vbench15-20261113` produced 15 decodable videos of 81 frames each. Its mean over the 16 VBench dimensions was **0.6789802014078797**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sana_video_2b_720p
```
