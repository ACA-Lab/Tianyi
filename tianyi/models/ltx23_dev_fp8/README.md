# LTX-2.3 Dev FP8

The FP8 development checkpoint runs a single audio/video stage with Euler, the normal schedule, 15 steps and CFG 4. The development weights provide the transformer and both decoders. [Publisher weights](https://huggingface.co/Lightricks/LTX-2.3-fp8/tree/1d756cd27fa11c0896c4dfee093cd1bf36c7f7a1) · [Workflow](workflow.json)

```sh
bash tianyi/models/ltx23_dev_fp8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_dev_fp8/sample.mp4
```

Run `M001111-vbench15-20261124` scored 15 videos at 960 × 544 with 121 frames at 24 fps. Its text-to-video proxy score averaged **0.614390** across the 16 VBench dimensions. [Frozen inputs and scoring](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_dev_fp8
```
