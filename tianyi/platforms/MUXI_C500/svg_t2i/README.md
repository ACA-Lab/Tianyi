# SVG-T2I on MetaX C500

SVG-T2I generates images from text using a Gemma 2 text encoder, a diffusion transformer and a DINOv3 feature decoder. The C500 launcher shares the A100 sampler and loads the [stage-four T274M checkpoint](https://huggingface.co/KlingTeam/SVG-T2I/tree/5ed7d0d575dc4368bbc60abe361591a252ef493b). It uses BF16, 50 DPM steps, guidance 4 and time shift 10 at 1024 × 1024.

## Inference

Accept the [Gemma 2 terms](https://huggingface.co/google/gemma-2-2b), set `HF_TOKEN` and point `MUXI_RENDER_DEVICE` to the allocated render node. Run from the repository root with the shared C500 image.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/svg_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
~~~

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts, using seeds 42–141. It scores the single-object and two-object groups on CPU and averages their accuracies for the overall score.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svg_t2i
~~~
