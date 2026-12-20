# Lucy-Edit-Dev on MetaX C500

Lucy-Edit-Dev applies a text edit to an existing video, for example changing the sky while keeping the scene and motion. C500 uses the same BF16 model, FP32 VAE, 50 inference steps and guidance 5 as the A100 runner. The launcher downloads the pinned [Decart weights](https://huggingface.co/decart-ai/Lucy-Edit-Dev/tree/cb201fdec1bca6e7c362e127392c1632c92d2576) from Hugging Face.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE`, and place the source clip in the mounted output directory.

~~~bash
tianyi/platforms/MUXI_C500/lucy_edit_dev/run.sh \
  --video /outputs/input.mp4 --prompt 'Make the sky golden at sunset' \
  --seed 42 --output /outputs/lucy-edit.mp4
~~~

## Evaluation

The [FiVE-Bench evaluator](../../../../evaluation/fivebench/README.md) downloads the same 100 input clips and annotations used on A100. It generates edited videos on C500 and scores the preserved and edited regions on CPU.

```sh
python3 -m evaluation.fivebench.evaluate_MUXIC500
```
