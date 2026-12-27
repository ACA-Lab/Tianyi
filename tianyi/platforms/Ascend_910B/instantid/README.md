# InstantID on Ascend 910B

The runner uses the largest face in the image. It downloads [SDXL](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0), [InstantID](https://huggingface.co/InstantX/InstantID) and [AntelopeV2](https://huggingface.co/vladmandic/insightface-faceanalysis).

```sh
bash tianyi/platforms/Ascend_910B/instantid/run.sh --image /workspace/tianyi/models/instantid/portrait.jpg \
  --prompt 'A studio portrait in soft light' --seed 42 --output /outputs/portrait.png
```

[Evaluate face identity](../../../../evaluation/coco_face_identity/) on 100 COCO captions. Set `NPU_ID=0,1,2,3,4,5,6,7` to split the requests across eight cards.

```sh
python3 -m evaluation.coco_face_identity.evaluate_ascend910b --model instantid
```
