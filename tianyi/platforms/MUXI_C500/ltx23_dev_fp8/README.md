# LTX 2.3 Dev FP8 on MetaX C500

LTX 2.3 Dev FP8 generates synchronized video and audio from text. The
shared workflow uses the FP8 checkpoint with BF16 sampling, 15 Euler steps,
the normal scheduler and guidance 4. It writes 121 frames at 960 × 544 and
24 fps. [LTX checkpoint](https://huggingface.co/Lightricks/LTX-2.3-fp8/tree/1d756cd27fa11c0896c4dfee093cd1bf36c7f7a1)
· [Text encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37)

Build the shared image from the repository root and select a render node.
The launcher downloads the pinned model files on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/ltx23_dev_fp8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23-fp8.mp4
```

The evaluation runs the same 15 prompts and seeds as A100. The CPU scorer
averages the 16 VBench video dimensions.
[VBench fixtures and setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_dev_fp8
```
