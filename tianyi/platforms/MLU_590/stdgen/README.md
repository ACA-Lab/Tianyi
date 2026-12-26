# StdGEN on MLU590

[StdGEN](https://github.com/hyz317/StdGEN) turns a front-view character illustration into a textured 3D mesh. It generates a canonical view and six views of the character, then reconstructs and refines the mesh without splitting it into parts.

## Inference

Run from the repository root with the shared MLU590 image.

Example input · [avatar.png](../../../models/stdgen/avatar.png)

```bash
tianyi/platforms/MLU_590/stdgen/run.sh \
  --image /workspace/tianyi/models/stdgen/avatar.png --seed 43
```

The first run downloads [StdGEN weights](https://huggingface.co/hyz317/StdGEN) and the [DINO configuration](https://huggingface.co/facebook/dino-vitb16) from Hugging Face and SAM weights from Meta. The mesh is saved to `outputs/stdgen/character.glb`.

The MLU runs canonicalization in BF16, multiview diffusion in FP16 and S-LRM in FP32. The CPU renders normal maps during the two mesh refinement passes.

## Evaluation

```bash
python3 evaluation/stdgen_broadside/evaluate_MLU590.py --model stdgen
```

The evaluator downloads eight [Broadside avatars](../../../../evaluation/stdgen_broadside/fixtures.json) and verifies the VRM checksums. Blender 4.0.2 renders each front view and exports its reference mesh. StdGEN reconstructs the characters with seeds 43–50.

The A100 and MLU evaluators share a CPU scorer. It samples 30,000 points per surface after alignment and reports mean symmetric Chamfer-L1 in metres. Lower is better. Results go to `outputs/stdgen_broadside_mlu590/metrics.json`. Use `--score-only` to rescore the saved meshes.
