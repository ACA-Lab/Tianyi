# Apple SHARP on MLU590

SHARP predicts a 3D scene from one photo. The inference launcher writes a
Gaussian splat PLY file in the author's coordinate system.
[Model and license](https://huggingface.co/apple/Sharp)

## Inference

```sh
bash tianyi/platforms/MLU_590/apple_sharp/run.sh --image /outputs/relief.jpg --output /outputs/relief.ply
```

## Evaluation

```sh
python3 evaluation/eth3d_sharp/evaluate_MLU590.py --model apple_sharp
```

The evaluator renders both directions of eight ETH3D relief pairs at the
original resolution and reports mean DISTS and LPIPS. It uses the gsplat 1.5.3
forward operators adapted to MLU tensors. [ETH3D evaluation](../../../../evaluation/eth3d_sharp/README.md)
