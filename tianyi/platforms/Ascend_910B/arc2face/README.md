# Arc2Face on Ascend 910B

The runner uses the largest face in the photo. It downloads [Arc2Face](https://huggingface.co/FoivosPar/Arc2Face) and the [SD 1.5 components](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).

```sh
bash tianyi/platforms/Ascend_910B/arc2face/run.sh --image /workspace/tianyi/models/arc2face/portrait.jpg \
  --seed 42 --output /outputs/portrait.png
```

[Evaluate 48 Wikimedia Commons portraits](../../../../evaluation/arc2face_identity/). Missing detections score zero.

```sh
python3 -m evaluation.arc2face_identity.evaluate_ascend910b
```
