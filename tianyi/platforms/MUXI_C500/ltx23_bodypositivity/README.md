# LTX-2.3 Bodypositivity on MetaX C500

This workflow applies the Bodypositivity adapter to LTX-2.3 and uses a slow
zoom of the input image as video guidance. It generates 17 frames at 576 × 320
and 24 fps with synchronized audio. Both platforms use eight Euler ancestral
CFG++ steps, CFG 1, target LoRA strength 1.0 and distilled LoRA strength 0.5.

Select a render node and use the shared C500 image.

Example input · [bear.jpg](../../../models/ltx23_bodypositivity/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx23_bodypositivity/run.sh \
  --image /workspace/tianyi/models/ltx23_bodypositivity/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/bodypositivity.mp4
```

The launcher downloads the public weights on first use.
[Bodypositivity adapter](https://huggingface.co/TheBurgstall/ltx-2.3-bodypositivity-lora/tree/0a1870ed21ce7c7c563e4889be604334ea625283) · [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_bodypositivity
```

The evaluator measures video quality on 15 synthetic zoom guides made from
the official VBench I2V conditions. It scores the ten video dimensions on CPU.
[Evaluation setup](../../../../evaluation/vbench_i2v/README.md)
