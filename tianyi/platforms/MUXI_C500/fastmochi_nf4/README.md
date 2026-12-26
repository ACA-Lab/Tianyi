# FastMochi NF4 on MetaX C500

[FastMochi](https://huggingface.co/FastVideo/FastMochi-diffusers) is a distilled text-to-video model. It generates 163 frames at 848 × 480 in eight diffusion steps. The [A100 configuration](../../../models/fastmochi_nf4/config.json) sets guidance to 1.5, an empty negative prompt and a CPU generator.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/fastmochi_nf4/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/fastmochi_nf4/sample.mp4
~~~

The first run downloads the checkpoint from Hugging Face, quantizes the transformer to NF4 on CPU and caches the decoded BF16 weights under `HF_HOME`. C500 uses model CPU offload and tiled VAE decoding. The output video runs at 24 fps.

## Evaluation

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) on the 15 fixed prompts with seeds 42 through 56.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastmochi_nf4
~~~
