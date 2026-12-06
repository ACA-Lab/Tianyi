# CLIP4Clip WebVid150K on MLU590

CLIP4Clip ranks videos by how well they match a caption. The runner uses the pinned [Searchium WebVid150K checkpoint](https://huggingface.co/Searchium-ai/clip4clip-webvid150k/tree/d2f89850fec28ac1e5cd27db2f0b76d7491e61ce) in FP32 and samples one frame per second using each video's integer frame rate. The output NumPy matrix has one row per caption and one column per video.

```sh
bash tianyi/platforms/MLU_590/clip4clip/run.sh \
    --video /outputs/cook.mp4 /outputs/dance.mp4 \
    --caption 'a cook prepares food' 'people dance to music' \
    --output /outputs/similarity_matrix.npy
```

```sh
python3 evaluation/msrvtt_clip4clip/evaluate_MLU590.py --model clip4clip
```

The [MSR-VTT evaluation](../../../../evaluation/msrvtt_clip4clip/) downloads and checks the same 15 clips as A100. It reports text-to-video Recall@1 and Recall@5, and video-to-text Recall@1.
