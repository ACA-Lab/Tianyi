# T3-Video

Generate 3840×2176 clips with the T3-Video Wan2.1 1.3B checkpoint. The launcher uses one A100, BF16 and tiled VAE decoding. It fetches the pinned T3-Video weights, the Wan2.1 base and the UMT5 tokenizer from Hugging Face. [Author weights](https://huggingface.co/APRIL-AIGC/T3-Video/tree/61288677b138afd081e057449c14e86586d72c1a)

Give the launcher a JSONL file with a prompt, seed and output path per line.

Example inputs · [sample-request.jsonl](sample-request.jsonl)

```json
{"seed":42,"output":"/outputs/t3_video-sample.mp4","prompt":"A swimmer crosses a still lake at sunrise."}
```

```bash
GPU_ID=0 tianyi/models/t3_video/run.sh --requests /workspace/tianyi/models/t3_video/sample-request.jsonl
```

See the [15-video evaluation](../../../evaluation/t3_video_vbench/) for the recorded VBench protocol.
