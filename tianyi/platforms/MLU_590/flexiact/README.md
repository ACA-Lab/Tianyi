# FlexiAct on MLU590

[FlexiAct](https://github.com/shiyi-zh0408/FlexiAct/tree/de9fe1d536732c4d1a384577b5ae54f8fc1730d7) transfers a learned action to the subject in a still image. This example uses the author's rotate action and RefAdapter with CogVideoX-5B-I2V. It produces 49 frames at 720 × 480 and 8 fps.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and [shared noise tables](../chronoedit_14b/README.md#inference). The first run downloads [CogVideoX](https://huggingface.co/zai-org/CogVideoX-5b-I2V) and the [FlexiAct checkpoints](https://huggingface.co/shiyi0408/FlexiAct) from Hugging Face. Both platforms use the [same revisions and sampling settings](../../../models/flexiact/config.json).

The prompt describes the subject, and the action checkpoint controls its motion.

Example input · [kitchen-00.jpg](../../../models/flexiact/kitchen-00.jpg)

```sh
bash tianyi/platforms/MLU_590/flexiact/run.sh \
  --image /workspace/tianyi/models/flexiact/kitchen-00.jpg \
  --prompt 'A yellow toy bulldozer on a table' \
  --seed 42 --output /outputs/rotate.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model flexiact
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) evaluates 15 image and prompt pairs with seeds 42–56. Each clip uses the rotate action, 20 DPM steps and guidance 6. The ten-dimension mean was 0.801543 on MLU590 and 0.800133 on A100.
