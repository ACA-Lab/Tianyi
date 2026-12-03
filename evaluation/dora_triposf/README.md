# Dora Level 1 TripoSF evaluation

The evaluator fetches five frozen Level 1 meshes using HTTP range requests. The model reconstructs each normalized input with seed 42 plus its position. Draw 20,000 surface points per mesh with seed 42 and compute the mean of both Euclidean nearest-neighbor distances in the normalized coordinate system, without ICP. The aggregate is the mean across the five geometry VAE reconstructions. [Dora-bench-256](https://huggingface.co/datasets/aruichen/Dora-bench-256/tree/72153f7578d8a0c33d8bf97e65c233e99feab57f)
