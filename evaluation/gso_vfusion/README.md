# VFusion3D GSO5

The evaluator uses view zero of five GSO scans and the original render-world transforms. It draws 20,000 points from each mesh with seed 42, normalizes each point cloud by its bounding-box diagonal and center, then runs rigid ICP for up to 20 iterations. The reported score averages both directions of the Euclidean nearest-neighbor distance and then averages across all five scans. [Fixture list](fixtures.json)
