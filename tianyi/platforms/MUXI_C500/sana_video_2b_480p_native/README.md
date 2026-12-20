# SANA-Video 2B 480p Native on MUXI C500

[SANA-Video 2B](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p) generates an 81-frame video from a text prompt. The native runner downloads the original checkpoint, Wan VAE and [Gemma text encoder](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it) from Hugging Face. It uses the [A100 configuration](../../../models/sana_video_2b_480p_native/config.json) and MACA's A100-compatible random stream.

## Inference

From the repository root, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The example writes an 832 × 480 clip at 16 fps to `outputs/sana-video-480p.mp4`.

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/sana_video_2b_480p_native/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/sana-video-480p.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/) generates 15 clips with seeds 42 through 56. Both platforms run 50 Flow DPM-Solver steps in BF16 with guidance 6, flow shift 8 and motion score 30.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sana_video_2b_480p_native
```
