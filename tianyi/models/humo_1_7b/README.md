# HuMo 1.7B

The TIA route uses one A100 and generates 97 frames at 832 × 480 and 25 fps. The VBench run uses the author's `audio1.wav` as conditioning for all 15 clips and scores the full video. [Author code](https://github.com/Phantom-video/HuMo/tree/845f44736e21be93aa5d8cf406b6eb01af9bff67) · [Checkpoints and settings](config.json)

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/humo_1_7b/run.sh --image /workspace/tianyi/models/humo_1_7b/input.jpg \
    --prompt "A person looks toward the camera." --output /outputs/generated.mp4
python3 evaluation/vbench_i2v/evaluate.py --model humo_1_7b
```

The archived VBench I2V score is **0.822169**. That run used a local Transformers conversion of OpenAI's original Whisper checkpoint. The launcher downloads OpenAI's published Transformers weights.
