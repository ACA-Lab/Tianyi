# CLIP4Clip WebVid150K

Rank local videos against text with the [Searchium checkpoint](https://huggingface.co/Searchium-ai/clip4clip-webvid150k). The runner downloads the weights and tokenizer from Hugging Face and writes a NumPy matrix with one row per caption and one column per video.

```bash
bash tianyi/models/clip4clip/run.sh --video clips/cook.mp4 clips/dance.mp4 \
    --caption 'a cook prepares food' 'people dance to music' \
    --output outputs/clip4clip/similarity_matrix.npy
```

[MSR-VTT retrieval evaluation](../../../evaluation/msrvtt_clip4clip/)
