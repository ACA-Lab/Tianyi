# LTX-2 Camera Control Jib Down

Generate a clip on one A100.

```sh
bash tianyi/models/ltx2_camera_jib_down/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_camera_jib_down/sample.mp4
```

The archived workflow sampled 65 frames at 576 × 320 with 8 steps and CFG 4. It encodes the output at 24 fps. The distilled LoRA also updates the text projection used by the 19B checkpoint. [Model release](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Down/tree/e468d94d6f30c601e4d7784adfa4aa8685de84b3) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_camera_jib_down
```

All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.637869**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
