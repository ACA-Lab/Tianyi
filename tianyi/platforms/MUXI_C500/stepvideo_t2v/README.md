# StepVideo T2V on MetaX C500

[StepVideo T2V](https://huggingface.co/stepfun-ai/stepvideo-t2v) generates a
short video from a text prompt. It uses the [A100 generation settings](../../../models/stepvideo_t2v/config.json)
with BF16 weights, 50 steps, guidance 9 and time shift 13. One C500 keeps
32 transformer blocks on the card and loads the last 16 as needed.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the assigned render node and place the
[shared math tables](../ctm_lsun_bedroom/README.md#inference) in `outputs/`.
The first run downloads the StepVideo weights from Hugging Face.
The model generates 34 frames at 992 × 544. StepVideo crops them to
960 × 540 and writes a 25 fps MP4.

```sh
bash tianyi/platforms/MUXI_C500/stepvideo_t2v/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/stepvideo_t2v/sample.mp4
```

## Evaluation

The [VBench T2V evaluator](../../../../evaluation/vbench_t2v/README.md)
uses 15 prompts with seeds 42–56 and reports the mean of 16 dimension
scores. Each clip starts in a new process.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model stepvideo_t2v
```
