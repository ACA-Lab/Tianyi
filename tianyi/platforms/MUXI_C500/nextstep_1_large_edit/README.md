# NextStep-1-Large-Edit on MetaX C500

[NextStep-1-Large-Edit](https://huggingface.co/stepfun-ai/NextStep-1-Large-Edit)
edits a photo from a text instruction. The StepFun pipeline center-crops
the RGB source to a 512 × 512 square before sampling.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/nextstep_1_large_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/nextstep_1_large_edit/run.sh \
  --image /workspace/tianyi/models/nextstep_1_large_edit/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/nextstep_1_large_edit/config.json)
uses 50 steps, text guidance 7.5, image guidance 2 and timestep shift 3.2.
Both platforms use BF16, SDPA and a constant guidance schedule.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds 42–91. ImgEdit Judge compares each
output to its source image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model nextstep_1_large_edit
```
