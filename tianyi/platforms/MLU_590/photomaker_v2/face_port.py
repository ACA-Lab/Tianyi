"""Detect faces and compute raw InsightFace embeddings on MLU."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from skimage import transform as trans

from .face_onnx_torch import OnnxTorchGraph

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _nms(dets, threshold=0.4):
    x1, y1, x2, y2, scores = [dets[:, i] for i in range(5)]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= threshold)[0] + 1]
    return keep


def _distance2bbox(points, distance, max_shape=None):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = x1.clip(0, max_shape[1])
        y1 = y1.clip(0, max_shape[0])
        x2 = x2.clip(0, max_shape[1])
        y2 = y2.clip(0, max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points, distance, max_shape=None):
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        if max_shape is not None:
            px = px.clip(0, max_shape[1])
            py = py.clip(0, max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


class ScrfdPort:
    def __init__(
        self,
        onnx_path: Path,
        device: str,
        input_mean=127.5,
        input_std=128.0,
        num_anchors=2,
    ):
        self.onnx_path = Path(onnx_path)
        self.device = device
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.fmc = 3
        self.strides = [8, 16, 32]
        self.num_anchors = int(num_anchors)
        self.use_kps = True
        self.nms_thresh = 0.4
        self.center_cache = {}
        self.graph = OnnxTorchGraph(
            self.onnx_path, device, strict_mlu=(device == "mlu:0")
        )
        if len(self.graph.output_names) != 9:
            raise RuntimeError("SCRFD port expects 9 graph outputs")

    def _blob(self, det_img, input_size):
        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / self.input_std,
            tuple(input_size),
            (self.input_mean,) * 3,
            swapRB=True,
        )
        return np.ascontiguousarray(blob, dtype=np.float32)

    def _run(self, blob):
        tensor = torch.from_numpy(blob).to(self.device)
        out = self.graph(tensor)
        return [x.detach().cpu().numpy().astype(np.float32, copy=False) for x in out]

    def _forward(self, det_img, threshold):
        input_size = (det_img.shape[1], det_img.shape[0])
        blob = self._blob(det_img, input_size)
        net_outs = self._run(blob)
        input_height, input_width = blob.shape[2], blob.shape[3]
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = net_outs[idx][0] if net_outs[idx].ndim == 3 else net_outs[idx]
            bbox_preds = (
                net_outs[idx + self.fmc][0]
                if net_outs[idx + self.fmc].ndim == 3
                else net_outs[idx + self.fmc]
            ) * stride
            kps_preds = (
                net_outs[idx + self.fmc * 2][0]
                if net_outs[idx + self.fmc * 2].ndim == 3
                else net_outs[idx + self.fmc * 2]
            ) * stride
            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)
            if key not in self.center_cache:
                anchor_centers = np.stack(
                    np.mgrid[:height, :width][::-1], axis=-1
                ).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self.num_anchors > 1:
                    anchor_centers = np.stack(
                        [anchor_centers] * self.num_anchors, axis=1
                    ).reshape((-1, 2))
                if len(self.center_cache) < 100:
                    self.center_cache[key] = anchor_centers
            else:
                anchor_centers = self.center_cache[key]
            pos_inds = np.where(scores >= threshold)[0]
            bboxes = _distance2bbox(anchor_centers, bbox_preds)
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            if self.use_kps:
                kpss = _distance2kps(anchor_centers, kps_preds)
                kpss = kpss.reshape((kpss.shape[0], -1, 2))
                kpss_list.append(kpss[pos_inds])
        return scores_list, bboxes_list, kpss_list

    def _candidates(self, img, input_size, threshold):
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio > model_ratio:
            new_height = int(input_size[1])
            new_width = int(new_height / im_ratio)
        else:
            new_width = int(input_size[0])
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        resized = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((int(input_size[1]), int(input_size[0]), 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized
        scores_list, bboxes_list, kpss_list = self._forward(det_img, threshold)
        if not scores_list or sum(score.size for score in scores_list) == 0:
            return (
                np.empty((0, 5), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
            )
        scores = np.vstack(scores_list)
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        return pre_det, kpss

    def detect(
        self, img_bgr, det_size=(640, 640), threshold=0.5, max_num=0, metric="default"
    ):
        pre_det_list, kpss_list = [], []
        pre_det, kpss = self._candidates(
            img_bgr, tuple(int(v) for v in det_size), float(threshold)
        )
        if pre_det.shape[0]:
            pre_det_list.append(pre_det)
            kpss_list.append(kpss)
        if not pre_det_list:
            return np.empty((0, 5), dtype=np.float32), np.empty(
                (0, 5, 2), dtype=np.float32
            )
        pre_det = np.vstack(pre_det_list).astype(np.float32, copy=False)
        kpss = np.vstack(kpss_list)
        order = pre_det[:, 4].argsort()[::-1]
        pre_det = pre_det[order, :]
        kpss = kpss[order, :, :]
        keep = _nms(pre_det, self.nms_thresh)
        det = pre_det[keep, :]
        kpss = kpss[keep, :, :]
        if max_num > 0 and det.shape[0] > max_num:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
            cy, cx = img_bgr.shape[0] // 2, img_bgr.shape[1] // 2
            offsets = np.vstack(
                ((det[:, 0] + det[:, 2]) / 2 - cx, (det[:, 1] + det[:, 3]) / 2 - cy)
            )
            dist = np.sum(np.power(offsets, 2.0), 0)
            values = area if metric == "max" else area - dist * 2.0
            bindex = values.argsort()[::-1][:max_num]
            det, kpss = det[bindex, :], kpss[bindex, :]
        return det, kpss


class ArcFacePort:
    def __init__(self, onnx_path: Path, device: str, input_mean=127.5, input_std=127.5):
        self.onnx_path = Path(onnx_path)
        self.device = device
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.graph = OnnxTorchGraph(
            self.onnx_path, device, strict_mlu=(device == "mlu:0")
        )
        if len(self.graph.output_names) != 1:
            raise RuntimeError("ArcFace port expects one graph output")

    def get_feat(self, aligned_bgr):
        blob = cv2.dnn.blobFromImage(
            aligned_bgr,
            1.0 / self.input_std,
            (112, 112),
            (self.input_mean,) * 3,
            swapRB=True,
        )
        tensor = torch.from_numpy(np.ascontiguousarray(blob, dtype=np.float32)).to(
            self.device
        )
        out = self.graph(tensor)[0]
        return out.detach().cpu().numpy().astype(np.float32, copy=False)


def _align(img_bgr, kps, image_size=112):
    tform = trans.SimilarityTransform()
    tform.estimate(kps.astype(np.float32), ARCFACE_DST)
    affine = tform.params[0:2, :]
    return cv2.warpAffine(img_bgr, affine, (image_size, image_size), borderValue=0.0)


class FacePort:
    """FaceAnalysis-compatible detection+recognition with learned graphs on MLU."""

    def __init__(self, model_dir: Path, device: str):
        self.detector = ScrfdPort(model_dir / "det_10g.onnx", device)
        self.recognizer = ArcFacePort(model_dir / "w600k_r50.onnx", device)

    def get(self, img_bgr, det_size=(640, 640), max_num=0):
        boxes, kps = self.detector.detect(img_bgr, det_size=det_size, max_num=max_num)
        faces = []
        for i in range(boxes.shape[0]):
            bbox = boxes[i, 0:4]
            det_score = float(boxes[i, 4])
            aligned = _align(img_bgr, kps[i])
            emb = self.recognizer.get_feat(aligned).reshape(-1)
            norm = float(np.linalg.norm(emb))
            normed = emb / norm if norm > 0 else emb
            faces.append(
                {
                    "bbox": bbox.astype(np.float32),
                    "det_score": det_score,
                    "kps": kps[i].astype(np.float32),
                    "embedding": emb.copy(),
                    "normed_embedding": normed.copy(),
                    "index": i,
                }
            )
        return faces

    def analyze_faces(self, img_bgr):
        sizes = [(640, 640), *((size, size) for size in range(640, 255, -64))]
        for size in sizes:
            faces = self.get(img_bgr, det_size=size)
            if faces:
                return faces
        return []
