# Remade Laughing

Example input · [portrait.jpg](portrait.jpg)

```sh
tianyi/models/remade_laughing/run.sh --image /workspace/tianyi/models/remade_laughing/portrait.jpg \
  --prompt "A person smiles and starts laughing." --output /outputs/laughing.mp4
```

The A100 workflow loads the scaled Wan2.1 FP8 weights as BF16. It uses 30 DPM++ steps and guidance 6 to generate 33 frames at 480 × 480 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Laughing)

```sh
python3 -m evaluation.vbench_i2v.evaluate --model remade_laughing
```

Archived run M001711 scored **0.8272891056865914** across ten VBench I2V dimensions on the 15 frozen inputs. [Evaluation](../../../evaluation/vbench_i2v/)
