# ControlNet Annotators OpenPose on MLU590

The OpenPose annotator detects BODY_18 keypoints and writes a pose map and keypoint arrays.

~~~sh
tianyi/platforms/MLU_590/annotators_openpose/run.sh \
  --image /outputs/person.jpg --output-dir /outputs/pose
python3 evaluation/coco_body_keypoints/evaluate_MLU590.py --model annotators_openpose
~~~

The evaluation reports COCO keypoint AP.

Place the input at `outputs/person.jpg`.
