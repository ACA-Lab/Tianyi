# SANA-Video 2B 720p on MLU590

[SANA-Video](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_720p/tree/dee6b63d48ebbc47682b30fcb3fb6525ea0018a6) generates 81 frames at 1280 × 704 and 16 fps from a text prompt. The native NVlabs pipeline uses Gemma 2 for text and the LTX-2 VAE for decoding. It shares the [A100 configuration](../../../models/sana_video_2b_720p_native/config.json) with 50 flow DPM-Solver steps, guidance 6, motion score 30 and flow shift 8.

## Inference

The launcher downloads the three pinned checkpoints from Hugging Face. For the initial noise, build the shared sine and cosine tables once on an A100 with PyTorch 2.6 and CUDA 12.4. Use the same `HF_HOME` on both hosts.

```sh
python3 -m scripts.build_mlu590_sincos
```

On MLU590, run the following command from the repository root.

```sh
bash tianyi/platforms/MLU_590/sana_video_2b_720p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana-video-720p.mp4
```

## Evaluation

VBench generates 15 videos on MLU590 and scores them on the CPU. The mean across 16 dimensions was 0.742408 on MLU590 and 0.756304 on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sana_video_2b_720p_native
```
