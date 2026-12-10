# Self-Forcing 2.1 I2V 1.3B F16 GGUF

The A100 run used the F16 checkpoint in the Wan VACE reference-image workflow. It generated 49 frames at 480 × 832 and 16 fps using 30 UniPC steps, the simple scheduler, shift 5 and CFG 5. [Checkpoint](https://huggingface.co/Nichonauta/Self-Forcing2.1-I2V-1.3B-GGUF/tree/ece66d0279c54c6fb7192807586198d15b2c944d) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/self_forcing_21_i2v_f16/run.sh --image /workspace/tianyi/models/self_forcing_21_i2v_f16/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/self_forcing.mp4
python3 evaluation/vbench_i2v/evaluate.py --model self_forcing_21_i2v_f16
```

Run `M001340-i2v-03` scored **0.712321** across 10 VBench I2V dimensions on 15 reference-image and prompt pairs. [Evaluation](../../../evaluation/vbench_i2v/README.md)
