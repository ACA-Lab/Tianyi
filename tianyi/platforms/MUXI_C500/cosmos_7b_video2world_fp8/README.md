# Cosmos 7B Video2World FP8 on MetaX C500

Cosmos Video2World animates a reference image following a text prompt. The
graph loads FP8 transformer and OldT5 weights, uses BF16 sampling and VAE
decoding, and runs 20 res_multistep steps with Karras scheduling and guidance
6.5. It writes 49 frames at 704 × 704 and 24 fps.
[Checkpoint](https://huggingface.co/calcuis/cosmos/tree/810eab47a39a26b0c2fdd4c737024f4682b8e9ec)
· [Workflow](../../../models/cosmos_7b_video2world_fp8/workflow.json)

Build the shared C500 image from the repository root and put the reference
image in the output directory. The launcher downloads the pinned weights.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/cosmos_7b_video2world_fp8/run.sh \
  --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/cosmos-video.mp4
```

The benchmark uses the same 15 reference images, prompts, and seeds as A100
and evaluates all ten VBench-I2V dimensions.
[VBench-I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cosmos_7b_video2world_fp8
```
