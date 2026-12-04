# Remade Fantasy Landscapes

The archived A100 run adapted the author's Wan2.1 T2V LoRA to the scaled FP8 Wan2.1 I2V checkpoint. It generates 9 frames at 384 × 384 and 8 fps with 12 UniPC steps, guidance 6 and flow shift 3. [Adapter](https://huggingface.co/Remade-AI/Fantasy-Landscapes)

```sh
tianyi/models/remade_fantasy_landscapes/run.sh --image landscape.jpg \
  --prompt "A river winds through a valley beneath floating islands." --output /outputs/fantasy.mp4
```

```sh
python3 -m evaluation.vbench_i2v.evaluate --model remade_fantasy_landscapes
```

The archived 15-input VBench I2V proxy score is **0.7456461005961951**. [Evaluation](../../../evaluation/vbench_i2v/)
