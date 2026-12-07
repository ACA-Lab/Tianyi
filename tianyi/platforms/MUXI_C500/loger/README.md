# LoGeR on MetaX C500

LoGeR estimates scene geometry from an ordered RGB sequence. It uses sliding-window attention and test-time updates to carry information across frames. C500 uses the same checkpoint, BF16 autocast and update settings as A100, with PyTorch math attention and eager test-time updates. [Model weights](https://huggingface.co/Junyi42/LoGeR/tree/a216ea49123e05cc3281a6237aef7d4bc4ca7550) · [Author source](https://github.com/Junyi42/LoGeR/tree/7685b7a41949e62ed8a69309642465aee4cb89ba)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to your allocated render node and put the input frames in the host's `outputs` directory. The first run downloads the model checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/loger/run.sh --images /outputs/first.png /outputs/second.png --output /outputs/geometry.npz
python3 evaluation/seven_scenes_depth/evaluate_MUXIC500.py --model loger
```

The evaluator runs frames 0 and 10 of 7-Scenes Chess sequence 03 jointly. It derives depth from the z-coordinate of the local points and aligns scale per frame before computing AbsRel. The mean was **0.066920** on C500 and **0.067030** on A100. [Evaluation](../../../../evaluation/seven_scenes_depth)
