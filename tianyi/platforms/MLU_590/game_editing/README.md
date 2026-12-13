# Game Editing on MLU590

[Game Editing](https://huggingface.co/Brian9999/game-editing/tree/8625d6aff06a55aa842d9c2e48269c700f9c72d6) relights a scene from a prompt and five G-buffer videos. The [author's Wan pipeline](https://github.com/AlayaLab/AlayaRenderer/tree/38351f63180a6f89bd51918859aa8a4d7580347f/game_editing) samples 81 frames at 832 × 480 with 50 steps and guidance 5. The MLU runs the BF16 model. The CPU computes the double-precision position embeddings and rotary transforms.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The [shared loader](../../../models/game_editing/infer.py) downloads the checkpoint and the [Wan2.1 base components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) from Hugging Face.

The first command creates the sample inputs in `outputs/gbuffers`. For your own scene, place the five 81-frame, 16 fps files there as `albedo.mp4`, `depth.mp4`, `metallic.mp4`, `normal.mp4` and `roughness.mp4`, then run the second command.

```sh
python3 evaluation/game_editing/evaluate_MLU590.py --model game_editing --prepare-only --output-dir outputs
bash tianyi/platforms/MLU_590/game_editing/run.sh --condition /outputs/gbuffers \
    --prompt 'Cold winter light with falling snow' --seed 0 --output /outputs/relit.mp4
```

The author exports the relit clip at 15 fps.

## Evaluation

```sh
python3 evaluation/game_editing/evaluate_MLU590.py --model game_editing
```

The [A100 input recipe](../../../../evaluation/game_editing/evaluate.py) builds one synthetic scene. VBench scores the generated video on ten custom-input dimensions and writes their mean to `outputs/game_editing/vbench_metrics.json`. This one-clip test covers visual quality and motion. It falls outside the 15-video benchmark and leaves G-buffer fidelity and real-scene performance untested.
