# RAVEN 1.3B on MetaX C500

[RAVEN](https://github.com/YanzuoLu/RAVEN/tree/927255c3c7f52ff4513a456f1cfe68726f68d919) generates short videos from text with a four-step consistency sampler. The C500 launcher uses the [A100 configuration](../../../models/raven/trial.yaml) with BF16, shift 5 and guidance 3.

## Inference

From the repository root, build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the [RAVEN checkpoint](https://huggingface.co/mvp-lab/RAVEN) and the [Wan 2.1 text encoder, tokenizer and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/raven/run.sh --prompt 'a person swimming in ocean' --seed 42
~~~

The video in `outputs/raven.mp4` contains 81 frames at 832 × 480 and 16 fps.

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 videos and averages the 16 dimension scores. The mean was **0.732511** on C500 and **0.742928** on A100.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model raven
~~~
