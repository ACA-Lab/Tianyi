# LongLive-RAG on MetaX C500

LongLive-RAG retrieves details from earlier video frames to guide later ones.
This short configuration generates 24 latent frames in blocks of three and
decodes them into 93 frames at 832 × 480 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the [generator, LoRA and memory encoder](https://huggingface.co/qixinhu11/LongLive-RAG)
and [Wan2.1 weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```sh
bash tianyi/platforms/MUXI_C500/longlive_rag/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with
seeds 42–56. The scorer runs on the same card and reports the mean of
16 dimensions for these short clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model longlive_rag
```
