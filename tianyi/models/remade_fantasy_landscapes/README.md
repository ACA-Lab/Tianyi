# Remade Fantasy Landscapes

The archived A100 run adapted the author's Wan2.1 T2V LoRA to the scaled FP8 Wan2.1 I2V checkpoint. It generates 9 frames at 384 × 384 and 8 fps with 12 UniPC steps, guidance 6 and flow shift 3. [Adapter](https://huggingface.co/Remade-AI/Fantasy-Landscapes)

Example input · [landscape.jpg](landscape.jpg)

```sh
tianyi/models/remade_fantasy_landscapes/run.sh --image /workspace/tianyi/models/remade_fantasy_landscapes/landscape.jpg \
  --prompt "A castle rises from the clouds as the camera moves forward." --output /outputs/fantasy.mp4
```

```sh
python3 -m evaluation.vbench_i2v.evaluate --model remade_fantasy_landscapes
```

The archived 15-input VBench I2V proxy score is **0.7456461005961951**. [Evaluation](../../../evaluation/vbench_i2v/)
