# RuneXX LTX-2.3 Workflows

The Basic I2V workflow uses LTX-2.3 22B Dev, the distilled LoRA at strength 0.5 and the x2 spatial upscaler. The first stage takes eight steps and the second takes three. The graph requests 832 × 480. All 15 archived MP4s encoded 25 frames at 832 × 448 and 24 fps, with audio. [Author’s workflow](https://huggingface.co/RuneXX/LTX-2.3-Workflows/blob/2b38e089a3bda031c3903970f888074fc9b4b7e9/LTX-2.3_-_I2V_T2V_Basic_for_checkpoint_models.json) · [Evaluation graph](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_runexx_workflows/run.sh --image /workspace/tianyi/models/ltx23_runexx_workflows/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_runexx_workflows/sample.mp4
```

The archived VBench I2V run distributed 15 clips over eight A100s, using one GPU per clip. The mean across ten video dimensions was **0.844186**. [Evaluation protocol and dataset](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_runexx_workflows
```
