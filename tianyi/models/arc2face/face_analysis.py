"""Load the antelopev2 detector used in Arc2Face inference and scoring."""

from insightface.app import FaceAnalysis

from tianyi.models.insightface_models import extract_pack


def load_detector(root, recognition=None, *, device="cuda"):
    pack = "antelopev2"
    extract_pack(root, pack, filenames={"scrfd_10g_bnkps.onnx"})
    modules = ["detection"]
    if recognition is not None:
        (root / "models" / pack / "arcface.onnx").symlink_to(recognition)
        modules.append("recognition")
    app = FaceAnalysis(
        name=pack,
        root=str(root),
        allowed_modules=modules,
        providers=["CPUExecutionProvider"]
        if device == "cpu"
        else ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(
        ctx_id=-1 if device == "cpu" else 0, det_size=(640, 640), det_thresh=0.5
    )
    return app


def largest_face(faces):
    return max(
        faces,
        key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]),
    )
