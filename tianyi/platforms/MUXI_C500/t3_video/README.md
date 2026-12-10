# T3-Video on MetaX C500

T3-Video generates 4K video from text using a Wan2.1 1.3B checkpoint.
The shared inference script generates 81 frames at 3840 × 2176 and 16 fps.
It uses BF16, 50 denoising steps, guidance 5 and tiled VAE decoding.
[Author weights](https://huggingface.co/APRIL-AIGC/T3-Video/tree/61288677b138afd081e057449c14e86586d72c1a)
· [Wan2.1 base and tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

Build the shared image from the repository root. Save the following request
in `outputs/requests.jsonl` and set the assigned C500 render node.

```json
{"prompt":"a person swimming in ocean","seed":42,"output":"/outputs/swimming.mp4"}
```

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/t3_video/run.sh --requests /outputs/requests.jsonl
```

Evaluation uses the same 15 prompts and seeds as A100. The dynamic degree
judge uses 960 × 544 clips. The other 15 VBench dimensions use the native
4K clips. [Evaluation setup](../../../../evaluation/t3_video_vbench/README.md)

```sh
python3 -m evaluation.t3_video_vbench.evaluate_MUXIC500
```
