# LTX-2 Camera Control Static

Generate a clip on one A100. The archived run used 8 steps at guidance scale 4 to sample 65 frames at 576 × 320 and 24 fps. [Model release](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Static/tree/ba623881aa5d59559a8b26c41beb4b28253b8cae) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx2_camera_static/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx2_camera_static/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.650268**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx2_camera_static
```
