# LTX-2.3 Bodypositivity

The archived workflow conditions the Bodypositivity adapter on a slow zoom derived from each still image. The source image is scaled and center-cropped, then encoded as a 17-frame H.264 control. All 480 LoRA targets are active. The 15 frozen prompts are passed verbatim. [Publisher weights](https://huggingface.co/TheBurgstall/ltx-2.3-bodypositivity-lora/tree/0a1870ed21ce7c7c563e4889be604334ea625283) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_bodypositivity/run.sh --image /workspace/tianyi/models/ltx23_bodypositivity/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/ltx23_bodypositivity/sample.mp4
```

Run `M002059-vbench15-20261124` scored all 15 videos with 17 frames at 576 × 320 and 24 fps. The mean over 10 VBench dimensions was **0.706039** (static-image-to-video-control proxy). [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_bodypositivity
```
