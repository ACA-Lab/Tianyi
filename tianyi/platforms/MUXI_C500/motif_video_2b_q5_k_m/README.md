# Motif-Video 2B Q5_K_M on MetaX C500

Motif-Video generates a short video from a text prompt. The C500 launcher uses the [A100 sampling settings](../../../models/motif_video_2b_q5_k_m/config.json), 50 FlowMatch Euler steps and adaptive projected guidance at scale 8. The [Q5_K_M transformer](https://huggingface.co/Motif-Technologies/Motif-Video-2B-GGUF) uses BF16 compute with the [Motif-Video 2B components](https://huggingface.co/Motif-Technologies/Motif-Video-2B).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. Follow the [one-time A100 table export](../pyramid_flow_sd3/README.md#inference) to place `a100-trig.npz` in `outputs/`. C500 uses the table to reproduce the first random draw for each seed.

~~~sh
bash tianyi/platforms/MUXI_C500/motif_video_2b_q5_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/motif_video_2b_q5_k_m/swimming.mp4
~~~

The first run downloads the weights from Hugging Face. Each clip contains 121 frames at 1280 × 736 and 24 fps.

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates 15 clips and averages the scores across 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model motif_video_2b_q5_k_m
~~~
