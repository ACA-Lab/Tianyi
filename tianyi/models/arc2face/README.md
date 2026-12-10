# Arc2Face

Arc2Face generates a new portrait conditioned on the largest face in the
reference image. The A100 configuration uses FP16, DPM-Solver Multistep, 25
steps and guidance scale 3. The launcher downloads the published weights and
the pinned ModelScope SD1.5 components.

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/arc2face/run.sh --image /workspace/tianyi/models/arc2face/portrait.jpg \
    --seed 42 --output outputs/portrait.png
python3 -m evaluation.arc2face_identity.evaluate
```

[Author code](https://github.com/foivospar/Arc2Face/tree/8f3acd701d17fda7fde4c9f1d170fc88fecbe9ad) · [Weights](https://huggingface.co/FoivosPar/Arc2Face/tree/321709b2e9697ea2a5bd06c8a51b340592333e1e) · [Evaluation](../../../evaluation/arc2face_identity/README.md)
