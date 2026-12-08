# CLIP4Clip on MetaX C500

CLIP4Clip ranks videos by how closely they match text. The runner samples frames at one-second intervals and writes a NumPy similarity matrix with one row per caption and one column per video. [Model weights](https://huggingface.co/Searchium-ai/clip4clip-webvid150k/tree/d2f89850fec28ac1e5cd27db2f0b76d7491e61ce)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input clips in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/clip4clip/run.sh \
  --video /outputs/cook.mp4 /outputs/dance.mp4 \
  --caption 'a cook preparing food' 'a person dancing' \
  --output /outputs/similarity_matrix.npy
```

The [MSR-VTT evaluation](../../../../evaluation/msrvtt_clip4clip/README.md) measures retrieval recall on 15 public video and caption pairs.

```sh
python3 -m evaluation.msrvtt_clip4clip.evaluate_MUXIC500
```
