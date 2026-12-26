# PhysX geometry on Google Scanned Objects

The evaluation uses the FIRE_ENGINE fixture. The reference is reconstructed from five public IBRNet depth views. The metric samples 20,000 surface points from the prediction, normalizes both bounding boxes, searches 24 orientations and fits rigid ICP. PhysX-Anything's archived symmetric Chamfer-L1 was **0.05924347098188917**. PhysX-Omni's archived score was **0.04856093268950129**. PhysX-Anything's archived object description identified it as an armchair. [GSO reference preparation](../gso_geometry/)

```sh
bash scripts/run_a100.sh a100-cu124-physx-anything python -m evaluation.physx_gso.evaluate --model physx_anything --output-dir /outputs/physx_anything_gso
bash scripts/run_a100.sh a100-cu124-physx-omni python -m evaluation.physx_gso.evaluate --model physx_omni --output-dir /outputs/physx_omni_gso
```

## PhysX-Omni on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/physx_omni/README.md#inference).
The evaluator downloads the [IBRNet renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE),
reconstructs FIRE_ENGINE from view 0 with seed 42, and runs the same
24-orientation ICP search as A100. The symmetric Chamfer-L1 distance is
saved in `outputs/physx_omni_gso_muxic500/metrics.json`. Lower values indicate a closer fit.

```sh
python3 -m evaluation.physx_gso.evaluate_MUXIC500 --model physx_omni
```

## PhysX-Anything on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/physx_anything/README.md#inference).
The evaluator downloads the same IBRNet renderings as PhysX-Omni and reconstructs
FIRE_ENGINE from view 0 with seed 42. It aligns the mesh to the reference with
rigid ICP and saves the symmetric Chamfer-L1 distance in
`outputs/physx_anything_gso_muxic500/metrics.json`. Lower values indicate a closer fit.

```sh
python3 -m evaluation.physx_gso.evaluate_MUXIC500 --model physx_anything
```
