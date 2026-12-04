# T2V-Turbo VC2

The A100 run used the VideoCrafter2 checkpoint and the author's distilled LoRA. The native BF16 sampler uses four steps and exports 16 frames at 512 × 320 and 8 fps. The launcher fetches the pinned author source and the two checkpoints. [Author code](https://github.com/Ji4chenLi/t2v-turbo/tree/eaae323f10d136796a33e8f5304ed50e40def570) · [Checkpoints and settings](config.json)

~~~bash
bash tianyi/models/t2v_turbo_vc2/run.sh --prompt 'A dog rides in a boat' \
    --output /outputs/generated.mp4
python3 evaluation/vbench_t2v/evaluate.py --model t2v_turbo_vc2
~~~

The archived score is **0.705351120608117** on the frozen 15-prompt, 16-dimension VBench run.
