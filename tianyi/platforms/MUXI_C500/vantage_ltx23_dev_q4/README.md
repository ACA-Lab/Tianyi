# Vantage LTX-2.3 Dev Q4_K_M on MetaX C500

[Vantage LTX-2.3](https://huggingface.co/vantagewithai/LTX-2.3-GGUF)
generates video with synchronized audio from a text prompt. The
[workflow](../../../models/vantage_ltx23_dev_q4/workflow.json) combines
the Q4_K_M transformer, the LTX-2.3 Dev decoders and a mixed FP4 Gemma
text encoder. It generates 33 frames at 576 × 320 and 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/vantage_ltx23_dev_q4/run.sh \
    --prompt "A train crosses a bridge over a river" --seed 42 \
    --output /outputs/train.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts
with seeds 42–56. The sampler takes 30 Euler ancestral CFG++ steps
with guidance 4. The CPU evaluator scores the video stream across
16 dimensions and excludes audio.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vantage_ltx23_dev_q4
```
