import torch
from torch.nn.functional import grid_sample, normalize

from .scatter import scatter_bool_add_
from .visibility import pack_views, plan_visibility, raster_with_schedule, read_schedule

SOURCE_WEIGHTS = (1.0, 0.4, 0.8, 1.0, 0.8, 0.4)
EPS = 0.05
CONFIDENCE = 0.2


def packed_normals(vertices, faces):
    triangles = vertices.index_select(0, faces.flatten()).reshape(-1, 3, 3)
    a, b, c = triangles.unbind(1)
    face_cross = torch.cross(b - a, c - a, dim=1)
    face_normals = normalize(face_cross, dim=1, eps=1e-6)
    vertex_cross = torch.cross(c - b, a - b, dim=1)
    accum = torch.zeros_like(vertices)
    for corner in faces.unbind(1):
        accum.index_add_(0, corner, vertex_cross)
    return face_normals, normalize(accum, dim=1, eps=1e-6)


def color_terms(faces, face_visible, normals, view, direction, rgba):
    face_normals, vertex_normals = normals
    # Source renormalizes selected face normals. Treat absent/zero entries
    # explicitly so a fixed-shape traversal never feeds NaN to grid_sample.
    magnitude = face_normals.norm(dim=1, keepdim=True)
    usable = magnitude > 0
    unit = face_normals / torch.where(usable, magnitude, 1.0)
    face_cos = (unit * direction).sum(1)
    selected = face_visible & usable[:, 0] & (face_cos < -EPS)
    face_mean_ok = (torch.where(face_visible, face_cos, 0.0).sum() < 0) & ~(
        face_visible & ~usable[:, 0]
    ).any()
    keys = (
        faces * selected[:, None].to(torch.int32) + selected[:, None].to(torch.int32)
    ).flatten()
    seen = torch.zeros(len(view) + 1, dtype=torch.bool, device=view.device)
    scatter_bool_add_(seen, dim=0, index=keys.to(torch.int64), value=True, reduce="add")
    ndc = view[:, :2] * 0.5
    valid = seen[1:] & ~((ndc.isnan() | (ndc < -1) | (ndc > 1)).any(1))
    grid = torch.where(valid[:, None], ndc, 0.0).reshape(1, -1, 1, 2)
    sample = grid_sample(
        rgba[None].flip((-1, -2)),
        grid,
        align_corners=False,
        padding_mode="reflection",
        mode="bilinear",
    )[0, :, :, 0].T.clamp(0, 1)
    colors = torch.where(valid[:, None], sample[:, :3], 0.0)
    alpha = torch.where(valid[:, None], sample[:, 3:], 0.0)
    vertex_normals = vertex_normals / vertex_normals.norm(
        dim=1, keepdim=True
    ).clamp_min(0.001)
    cosine = (vertex_normals * direction).sum(1, keepdim=True)
    return valid, colors, alpha, cosine, face_mean_ok


@torch.no_grad()
def aggregate(faces, visibility, normals, views, directions, rgba, original):
    """Source smooth confidence blend against the independently packed"""
    counts = torch.zeros_like(original[:, :1])
    values = torch.zeros_like(original)
    health = []
    for i, multiplier in enumerate(SOURCE_WEIGHTS):
        _valid, colors, alpha, cosine, ok = color_terms(
            faces, visibility[i], normals, views[i], directions[i], rgba[i]
        )
        weight = cosine.abs().square() * multiplier * alpha
        counts.add_(weight)
        values.add_(colors * weight)
        health.append(ok)
    confident = counts > CONFIDENCE
    normalized = values / torch.where(confident, counts, 1.0)
    confidence = torch.full_like(counts, CONFIDENCE)
    smooth = (original * (confidence - counts) + values) / confidence
    result = torch.where(confident, normalized, smooth)
    return result, counts[:, 0] >= CONFIDENCE, counts, torch.stack(health)


def adjacency(faces, vertex_count):
    """Return directed COO rows/columns and FP32 weights, with zero padding.

    Original Meshes deduplicates unordered edges. Stable int32 sorts avoid
    multiplying two vertex indices into one overflowing key.
    """
    a, b, c = faces.unbind(1)
    source = torch.cat((a, b, c))
    target = torch.cat((b, c, a))
    left, right = torch.minimum(source, target), torch.maximum(source, target)
    _, order = right.sort(stable=True)
    left, right = (v.index_select(0, order.to(torch.int32)) for v in (left, right))
    left, order = left.sort(stable=True)
    right = right.index_select(0, order.to(torch.int32))
    unique = torch.cat(
        (
            torch.ones_like(left[:1], dtype=torch.bool),
            (left[1:] != left[:-1]) | (right[1:] != right[:-1]),
        )
    )
    row = torch.cat((left, right))
    col = torch.cat((right, left))
    flags = torch.cat((unique, unique)).to(torch.float32)
    degree = flags.new_zeros(vertex_count)
    degree.index_add_(0, row, flags)
    weight = flags / degree.index_select(0, row).clamp_min(1.0)
    return row, col, weight


def update(colors, colored, fixed, row, col, weight):
    count_src = colored.index_select(0, col) * weight
    colors_src = colors.index_select(0, col) * count_src[:, None]
    rgb = torch.zeros_like(colors).index_add_(0, row, colors_src)
    count = torch.zeros_like(colored).index_add_(0, row, count_src)
    covered = count > 0
    positive = ~fixed & covered
    rgb = rgb / torch.where(covered, count, 1.0)[:, None]
    return torch.where(positive[:, None], rgb, colors), torch.where(
        fixed, colored, covered.to(colored.dtype)
    )


@torch.no_grad()
def complete(colors, fixed, edges, read_total):
    """Diffuse vertex colors across unseen regions, then smooth for as many rounds as propagation took."""
    colors, colored = colors.clone(), fixed.to(colors.dtype)
    total_colored = read_total(colored)
    rounds, stage, steps = 0, False, 0
    while not stage or rounds > 0:
        colors, colored = update(colors, colored, fixed, *edges)
        new_total = read_total(colored)
        if new_total > total_colored:
            total_colored = new_total
            rounds += 1
        else:
            stage = True
            rounds -= 1
        steps += 1
        if rounds > 10000:
            break
    return colors, colored, steps


@torch.no_grad()
def project_reconstructor_colors(
    meshes,
    image_list,
    *,
    cameras_list,
    camera_focal,
    resolution,
    weights,
    device,
    complete_unseen,
    confidence_threshold,
):
    from pytorch3d.renderer.mesh.textures import TexturesVertex

    if (
        len(meshes) != 1
        or len(cameras_list) != 6
        or len(image_list) != 6
        or resolution != 1024
        or camera_focal != 0.5
        or confidence_threshold != 0.2
        or complete_unseen is not True
        or tuple(map(float, weights))
        != tuple(float(torch.tensor(w, dtype=torch.float32)) for w in SOURCE_WEIGHTS)
    ):
        raise ValueError(
            "Expected one mesh, six 1024px views and UP2You projection weights"
        )
    target = torch.device(device)
    vertices = meshes.verts_packed()
    if (
        vertices.device != target
        or vertices.dtype != torch.float32
        or len(vertices) >= 2**31
    ):
        raise ValueError("Expected FP32 packed vertices with int32 indices")
    faces = meshes.faces_packed().to(torch.int32)
    rotation = torch.cat([camera.R for camera in cameras_list])
    translation = torch.cat([camera.T for camera in cameras_list])
    views, packed = pack_views(vertices, faces, rotation, translation)
    masks = []
    for triangles in packed.unbind(0):
        plan = plan_visibility(triangles)
        masks.append(raster_with_schedule(plan, read_schedule(plan)))
    del packed
    normals = packed_normals(vertices, faces)
    fused, seeds, _counts, front = aggregate(
        faces,
        torch.stack(masks),
        normals,
        views,
        rotation[:, :, 2],
        image_list,
        meshes.textures.verts_features_packed(),
    )
    if not bool(front.all().cpu()):
        raise RuntimeError("Visible faces must point towards the camera")
    fused, _, _ = complete(
        fused,
        seeds,
        adjacency(faces, len(vertices)),
        lambda mask: float(mask.sum().reshape(1).cpu().tolist()[0]),
    )
    if not bool(fused.isfinite().all().cpu()):
        raise RuntimeError("Non-finite vertex colors after propagation")
    meshes.textures = TexturesVertex(verts_features=[fused])
    return meshes.detach()
