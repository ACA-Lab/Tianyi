# CLIP4Clip WebVid150K

Rank local videos against text with the [Searchium checkpoint](https://huggingface.co/Searchium-ai/clip4clip-webvid150k). The runner downloads the weights and tokenizer from Hugging Face and writes a NumPy matrix with one row per caption and one column per video.

Example inputs · [road-motion.mp4](road-motion.mp4) · [avatar-motion.mp4](avatar-motion.mp4)

```bash
bash tianyi/models/clip4clip/run.sh --video /workspace/tianyi/models/clip4clip/road-motion.mp4 /workspace/tianyi/models/clip4clip/avatar-motion.mp4 \
    --caption 'a moving view of a road' 'a moving view of an illustrated character' \
    --output outputs/clip4clip/similarity_matrix.npy
```

[MSR-VTT retrieval evaluation](../../../evaluation/msrvtt_clip4clip/)
