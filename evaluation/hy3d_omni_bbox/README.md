# Hunyuan3D-Omni bounding-box evaluation

The evaluator uses view zero and the watertight mesh for one HY3D-Bench test object. It divides the ground-truth mesh extents by their largest dimension and passes them to the model alongside the image. The score uses 20,000 surface samples per mesh, independent bounding-box normalization, and up to 20 rigid ICP iterations before symmetric Chamfer-L1. [Frozen fixture](../hy3d_test_object/fixture.json)
