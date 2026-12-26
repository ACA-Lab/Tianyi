# Reloc3r-512 on Ascend 910B

[Reloc3r-512](https://huggingface.co/siyan824/reloc3r-512/) estimates relative camera poses for every image pair.

```bash
frames=/workspace/tianyi/models/reloc3r_512
bash tianyi/platforms/Ascend_910B/reloc3r_512/run.sh --images "$frames/kitchen-00.jpg" "$frames/kitchen-08.jpg" --output /outputs/poses.npz
```

[Measure AUC@20° over the first 25 CO3D scenes](../../../../evaluation/co3d_reloc3r/).

```bash
python3 -m evaluation.co3d_reloc3r.evaluate_ascend910b --model reloc3r_512
```
