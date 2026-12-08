# SANA-Video 2B 720p on MLU590

SANA-Video generates video from a text prompt. The transformer, Gemma 2 encoder and tiled LTX-2 VAE run in BF16 on one MLU590. The pipeline offloads idle components to CPU memory. The command below produces 81 frames at 1280 × 704 and 16 fps with 50 steps and guidance 6. [Checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_720p_diffusers/tree/82de0b2398cd16435d3f6621778f9e89ffa096cb)

Use the shared `tianyi:mlu590-comfyui` image built from `dockerfiles/Dockerfile_MLU590`.

```sh
tianyi/platforms/MLU_590/sana_video_2b_720p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana_video_2b_720p/sample.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sana_video_2b_720p
```

The evaluation uses the same 15 prompts, seeds and 16 VBench dimensions as A100. Videos and scores are saved in `outputs/sana_video_2b_720p/vbench-t2v15-mlu590/`. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
