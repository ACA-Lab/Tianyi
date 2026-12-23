# GSO tableware reconstruction

```sh
python3 evaluation/gso_tableware/evaluate.py --model openlrm_obj_base
```

The evaluator combines the RGB rendering of `TABLEWARE_SET` with its object mask as the alpha channel. It extracts view 0 of IBRNet object `5pYaaCZLC4v` from the public 7.48 GB archive and downloads the original CC BY 4.0 mesh from GoogleResearch on Gazebo Fuel. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects) · [GoogleResearch mesh](https://app.gazebosim.org/GoogleResearch/fuel/models/TABLEWARE_SET)

The scorer samples 20,000 surface points from each mesh using seed 42. It applies the recorded scan-to-render transformation to the reference, centers each cloud on its own bounding box, and scales each box diagonal to one. Rigid ICP fits rotation and translation. The score averages the mean nearest-neighbor distance in each direction. The generated mesh, per-mesh diagonals, ICP matrix and score are in `outputs/<model>/gso_tableware/`. [Fixture](fixture.json)
