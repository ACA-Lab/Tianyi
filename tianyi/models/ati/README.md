# ATI

The A100 run used four GPUs with FSDP and Ulysses sequence parallelism. The loader casts the published FP32 DiT weights to BF16. ATI preserves the input aspect ratio within the native 832 × 480 area and generates 81 frames at 16 fps in 40 steps. Pass point tracks with --track, or use the author's fish trajectory, which is also the frozen trajectory for all 15 VBench inputs. [Author code](https://github.com/bytedance/ATI/tree/1a002caf7bb55cfb016dcc670c357bd803af3a0d) · [Checkpoints and settings](config.json)

Example input · [bear.jpg](bear.jpg)

~~~bash
bash tianyi/models/ati/run.sh --image /workspace/tianyi/models/ati/bear.jpg --prompt 'A brown bear holds a fish in the river.' \
    --output /outputs/generated.mp4
~~~

## Evaluation

~~~bash
python3 evaluation/vbench_i2v/evaluate.py --model ati
~~~

The archived 10-dimension VBench I2V score is **0.843435**.
