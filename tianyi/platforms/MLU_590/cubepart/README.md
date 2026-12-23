# CubePart on MLU590

[CubePart](https://huggingface.co/Roblox/cubepart) splits a GLB mesh into named parts. One MLU590 encodes the shape, denoises the parts and decodes them in sequence. Warp extracts triangle meshes on the CPU.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads CubePart and the Qwen configuration from Hugging Face and the text encoder from ModelScope. For the A100 noise sequence, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `$HF_HOME/tianyi/a100-sincos` to the same cache location on the MLU host.

Place the input in `outputs/`. The default 50-step run writes one GLB per part and a combined scene in `outputs/cubepart/`.

```bash
bash tianyi/platforms/MLU_590/cubepart/run.sh \
  --mesh /outputs/example.glb --parts "Seat" "Steering Wheel" "Frame"
```

## Evaluation

The [PartObjaverse-Tiny](https://huggingface.co/datasets/yhyang-myron/PartObjaverse-Tiny) example uses one object with seven named parts, 128,000 input points, seed 42, 10 DPM-Solver steps and guidance 7.5. The score averages the symmetric squared Chamfer distances across the seven parts, with 10,000 surface samples per part.

```bash
python3 evaluation/partobjaverse_cubepart/evaluate_MLU590.py --model cubepart
```
