# LingBot 1.3B on MetaX C500

LingBot 1.3B is a text-to-video checkpoint. Its ComfyUI extension also
accepts a reference image through an experimental image-to-video workflow.
The archived workflow uses BF16 and 20 Flow-UniPC steps to generate 41
frames at 832 × 480 and 24 fps.

Run from the repository root with the shared C500 image and an allocated
render node.

Example input · [source.jpg](../../../models/lingbot_13b_comfy/source.jpg)

```sh
tianyi/platforms/MUXI_C500/lingbot_13b_comfy/run.sh \
  --image /workspace/tianyi/models/lingbot_13b_comfy/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot.mp4
```

The launcher downloads the pinned transformer, text encoder, and VAE on
first use. [Model weights](https://huggingface.co/realrebelai/LingBot_ComfyUI/tree/65ede0df6bf6f7800aa74622b5048c769298d966)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_13b_comfy
```

The evaluator generates one clip per frozen VBench reference image and
prompt and scores the ten I2V dimensions on CPU.
[Evaluation](../../../../evaluation/vbench_i2v/README.md)
