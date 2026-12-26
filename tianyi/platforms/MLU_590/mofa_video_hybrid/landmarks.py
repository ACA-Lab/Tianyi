"""Project SadTalker 3DMM coefficients into the source image."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from scipy.io import loadmat
from src.face3d.models.bfm import ParametricFaceModel
from src.face3d.util.preprocess import align_img
from src.utils.init_path import init_path
from src.utils.preprocess_fromvideo import CropAndExtract, split_coeff

REPO = "MyNiuuu/MOFA-Video-Hybrid"
REVISION = "dd58387ab6eb1d050871f23426a953a8161e8c27"
SADTALKER = Path("/opt/tianyi/mofa-hybrid/sadtalker_video2pose")


def landmark_assets():
    return (
        Path(
            snapshot_download(
                REPO,
                revision=REVISION,
                allow_patterns=[
                    "ckpts/sad_talker/SadTalker_V0.0.2_256.safetensors",
                    "ckpts/sad_talker/BFM_Fitting/BFM_model_front.mat",
                    "ckpts/sad_talker/BFM_Fitting/similarity_Lm3D_all.mat",
                    "ckpts/gfpgan/alignment_WFLW_4HG.pth",
                    "ckpts/gfpgan/detection_Resnet50_Final.pth",
                ],
            )
        )
        / "ckpts"
    )


def detect_mask(path, count):
    points = np.loadtxt(path).astype(np.float32).reshape(count, 68, 2)
    return np.isfinite(points).all(axis=(1, 2)) & ~np.all(points == -1, axis=(1, 2))


def with_motion(source, expression):
    full = np.repeat(source, len(expression), axis=0)
    full[:, 80:144] = expression[:, :64]
    full[:, 224:227] = expression[:, 64:67]
    full[:, 254:] = expression[:, 67:]
    return full


class LandmarkExtractor:
    def __init__(self):
        assets = landmark_assets()
        ckpt = assets / "sad_talker"
        paths = init_path(str(ckpt), str(SADTALKER / "src/config"), 256, False, "full")
        cwd = Path.cwd()
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "ckpts").symlink_to(assets, target_is_directory=True)
            os.chdir(workspace)
            try:
                self.extractor = CropAndExtract(paths, "mlu:0")
            finally:
                os.chdir(cwd)
        self.face = ParametricFaceModel(
            bfm_folder=str(ckpt / "BFM_Fitting"),
            camera_distance=10.0,
            focal=1015.0,
            center=112.0,
            is_train=False,
            default_name="BFM_model_front.mat",
        )
        self.face.to("mlu:0")

    def source_coeffs(self, image, work):
        work.mkdir(parents=True, exist_ok=True)
        path, _, crop = self.extractor.generate(
            str(image), str(work), "full", source_image_flag=True, pic_size=256
        )
        if path is None:
            raise ValueError(f"No face detected in {image}")
        source = loadmat(path)
        return source["full_3dmm"], source["trans_params"][0], crop

    @torch.no_grad()
    def project(self, coefficients, transform, crop):
        clx, cly, _, _ = crop[1]
        lx, ly, rx, ry = crop[2]
        left, top = int(clx + lx), int(cly + ly)
        width = int(clx + rx) - left
        height = int(cly + ry) - top
        shift = np.array([[int(transform[5]), int(transform[6])]])
        scale = np.array([[width / 256, height / 256]])
        rows = []
        for coefficient in coefficients:
            tensor = torch.tensor(coefficient[None, :], device="mlu:0")
            points = self.face.compute_for_render(tensor)[3].cpu().numpy().squeeze()
            points[:, 1] = 224 - points[:, 1]
            rows.append((points + shift) / float(transform[2]) * scale + [[left, top]])
        return np.asarray(rows, dtype=np.float32)

    def extract(self, image, video, work):
        source, transform, crop = self.source_coeffs(image, work / "image")
        driver = work / "driver"
        driver.mkdir()
        path, _, _ = self.extractor.generate(
            str(video), str(driver), "full", source_image_flag=False, if_smooth=True
        )
        if path is None:
            raise ValueError(f"No face detected in {video}")
        expression = loadmat(path)["coeff_3dmm"]
        detections = detect_mask(
            driver / f"{video.stem}_landmarks.txt", len(expression)
        )
        source_detected = detect_mask(work / "image" / f"{image.stem}_landmarks.txt", 1)
        detected = np.concatenate([source_detected, detections])
        projected = self.project(
            np.concatenate([source, with_motion(source, expression)]), transform, crop
        )
        return projected, detected

    def individual_frames(self, video):
        reader = cv2.VideoCapture(str(video))
        frames = []
        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            reader.release()
        if len(frames) != 25:
            raise ValueError(f"Expected 25 frames in {video}, found {len(frames)}")
        cropped, _, _ = self.extractor.propress.crop(frames, still=False, xsize=512)
        for frame in cropped:
            image = Image.fromarray(cv2.resize(frame, (256, 256)))
            try:
                points = np.asarray(
                    self.extractor.propress.predictor.extract_keypoint(image),
                    dtype=np.float32,
                ).reshape(-1, 2)
            except IndexError:
                points = np.empty((0, 2), dtype=np.float32)
            if (
                points.shape != (68, 2)
                or not np.isfinite(points).all()
                or np.all(points == -1)
            ):
                yield image, None
            else:
                yield image, points

    def detect_frames(self, video):
        mask = [points is not None for _, points in self.individual_frames(video)]
        return np.asarray([True, *mask])

    @torch.no_grad()
    def extract_partial(self, image, video, work):
        source, transform, crop = self.source_coeffs(image, work)
        rows = np.full((26, 68, 2), np.nan, dtype=np.float32)
        mask = np.zeros(26, dtype=bool)
        rows[0] = self.project(source, transform, crop)[0]
        mask[0] = True
        for index, (frame, points) in enumerate(self.individual_frames(video), 1):
            if points is None:
                continue
            points[:, 1] = frame.height - 1 - points[:, 1]
            _, aligned, _, _ = align_img(frame, points, self.extractor.lm3d_std)
            pixels = torch.tensor(
                np.asarray(aligned) / 255.0, device="mlu:0", dtype=torch.float32
            )
            coeff = self.extractor.net_recon(pixels.permute(2, 0, 1).unsqueeze(0))
            parts = split_coeff(coeff)
            expression = (
                torch.cat([parts["exp"], parts["angle"], parts["trans"]], dim=1)
                .cpu()
                .numpy()
            )
            rows[index] = self.project(
                with_motion(source, expression), transform, crop
            )[0]
            mask[index] = True
        return rows, mask
