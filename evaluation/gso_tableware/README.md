# GSO tableware reconstruction

```sh
python3 evaluation/gso_tableware/evaluate.py --model openlrm_obj_base
```

One view of the Google Scanned Objects `TABLEWARE_SET` provides the model input. The evaluator extracts view 0 of IBRNet object `5pYaaCZLC4v` from the public 7.48 GB archive. For OpenLRM, Hunyuan3D-2 and Hunyuan3D-2.1 it combines the rendering with the supplied mask to recover the original RGBA input. The original CC BY 4.0 mesh comes from GoogleResearch on Gazebo Fuel. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects) · [GoogleResearch mesh](https://app.gazebosim.org/GoogleResearch/fuel/models/TABLEWARE_SET)

The scorer samples 20,000 surface points from each mesh using seed 42. It applies the recorded scan-to-render transformation to the reference, centers each cloud on its own bounding box, and scales each box diagonal to one. Rigid ICP fits rotation and translation. The score averages the mean nearest-neighbor distance in each direction. The generated mesh, per-mesh diagonals, ICP matrix and score are in `outputs/<model>/gso_tableware/`. [Fixture](fixture.json)

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator uses the same RGBA input, mesh extraction settings and scoring as A100. It saves the reconstruction and per-run metrics under `outputs/<model>/gso_tableware_muxic500`. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_obj_small
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_obj_base
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_obj_large
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_mix_large
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model hunyuan3d_2_shape
```

[OpenLRM Small](../../tianyi/platforms/MUXI_C500/openlrm_obj_small/README.md)
uses the single tableware object. Scoring both archived meshes with the
same evaluator gave Chamfer distances of **0.029009** on C500 and
**0.028946** on A100.

Hunyuan3D-2 uses the 50-step FP16 shape stage on both platforms. Chamfer-L1
was 0.017140 on C500 and 0.017186 on A100 on this fixture.

For [Hunyuan3D-2.1](../../tianyi/platforms/MUXI_C500/hunyuan3d_21_shape/README.md),
place the A100 lookup table in `outputs/a100-trig.npz`. Both platforms use
the masked view and seed 42. On this single object, Chamfer-L1 was
0.030350 on C500 and 0.030787 on A100.

```sh
TIANYI_ASSET_DIR="$PWD/outputs" python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model hunyuan3d_21_shape
```
