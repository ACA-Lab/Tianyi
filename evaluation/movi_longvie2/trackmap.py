"""Render MOVi rigid-object motion as a LongVie pointmap condition."""

import numpy as np
import pyarrow.parquet as pq


def quaternion_matrix_wxyz(q):
    w, x, y, z = np.asarray(q, dtype=np.float64)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def project(world, world_to_camera, K, sx, sy, crop_top):
    cam = (world_to_camera[:3, :3] @ world.T).T + world_to_camera[:3, 3]
    z = -cam[:, 2]
    homog = (K @ cam.T).T
    uv = homog[:, :2] / homog[:, 2:3]
    uv[:, 0] *= sx
    uv[:, 1] = uv[:, 1] * sy - crop_top
    return uv, z


def mesh_catalog(path):
    rows = pq.read_table(path).to_pylist()
    return {
        r["shape"]: (
            np.asarray(r["vertices"], np.float64),
            np.asarray(r["faces"], np.int64),
        )
        for r in rows
    }


def grid_points(target_h, target_w, interp_h=384, interp_w=576, grid_size=50):
    step_x, step_y = interp_w // 64, interp_h // 64
    gx = step_x + np.linspace(0, interp_w - 2 * step_x, grid_size)
    gy = step_y + np.linspace(0, interp_h - 2 * step_y, grid_size)
    gx, gy = np.meshgrid(gx, gy)
    return np.stack(
        [gx.ravel() * target_w / interp_w, gy.ravel() * target_h / interp_h], axis=1
    )


def hit_grid(points2d, objects, camera_to_world, K, sx, sy, crop_top):
    n = len(points2d)
    hit_depth = np.full(n, np.inf)
    hit_obj = np.full(n, -1, dtype=np.int32)
    hit_local = np.zeros((n, 3), np.float64)
    W2C = np.linalg.inv(camera_to_world)
    for oi, obj in enumerate(objects):
        verts, faces = obj["verts"], obj["faces"]
        rot = obj["rot"]
        pos = obj["pos"]
        scale = obj["scale"]
        local_verts = verts * scale
        world_verts = pos + local_verts @ rot.T
        uv, depth = project(world_verts, W2C, K, sx, sy, crop_top)
        for tri in faces:
            pts = uv[tri]
            ds = depth[tri]
            if np.any(ds <= 1e-4) or not np.isfinite(pts).all():
                continue
            # Vectorized barycentric test over the 2,500 fixed SpaTracker grid points.
            v0 = pts[1] - pts[0]
            v1 = pts[2] - pts[0]
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-8:
                continue
            q = points2d - pts[0]
            b1 = (q[:, 0] * v1[1] - v1[0] * q[:, 1]) / den
            b2 = (v0[0] * q[:, 1] - q[:, 0] * v0[1]) / den
            b0 = 1.0 - b1 - b2
            inside = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
            ids = np.flatnonzero(inside)
            if not len(ids):
                continue
            lambdas = np.stack([b0[ids], b1[ids], b2[ids]], axis=1)
            recip = np.sum(lambdas / ds[None, :], axis=1)
            d = 1.0 / recip
            better = d < hit_depth[ids]
            ids = ids[better]
            lambdas = lambdas[better]
            recip = recip[better]
            d = d[better]
            if not len(ids):
                continue
            corr = (lambdas / ds[None, :]) / recip[:, None]
            hit_local[ids] = corr @ verts[tri]
            hit_depth[ids] = d
            hit_obj[ids] = oi
    return hit_obj, hit_local, hit_depth


def render_tracks(ann, meshes):
    poses = np.asarray(ann["positions"], np.float64)
    quats = np.asarray(ann["quaternions"], np.float64)
    shapes = ann["shape"]
    sizes = np.asarray(ann["size"], np.float64)
    K = np.asarray(ann["camera"]["K"], np.float64)
    C2W = np.asarray(ann["camera"]["R"], np.float64)
    src_w, src_h = 256, 256
    W, H = 832, 480
    # Match LongVie's SpaTracker preprocessing for square input: scale to width,
    # center crop vertically to 832x480. The same crop is applied to RGB/depth.
    scale = W / src_w
    resized_h = int(round(src_h * scale))
    crop_top = (resized_h - H) // 2
    sx = scale
    sy = scale
    objects = []
    for i, shape in enumerate(shapes):
        v, f = meshes[shape]
        objects.append({"verts": v, "faces": f, "scale": sizes[i], "obj_index": i})
    # MOVi's floor is the static dome slab at world origin with size 2.
    if "dome" in meshes:
        v, f = meshes["dome"]
        objects.append({"verts": v, "faces": f, "scale": 2.0, "obj_index": -1})
    grid = grid_points(H, W)
    frame0_objs = []
    for obj in objects:
        if obj["obj_index"] < 0:
            pos = np.zeros(3)
            rot = np.eye(3)
        else:
            pos = poses[0, obj["obj_index"]]
            rot = quaternion_matrix_wxyz(quats[0, obj["obj_index"]])
        frame0_objs.append(dict(obj, pos=pos, rot=rot))
    # Project the first-frame mesh surfaces and keep the nearest hit per track.
    ids, local, _ = hit_grid(grid, frame0_objs, C2W, K, sx, sy, crop_top)
    W2C = np.linalg.inv(C2W)
    # Keep background points static at a far positive depth; actual geometry
    # hits are carried by the corresponding rigid object (or static floor).
    tracks = np.zeros((len(poses), len(grid), 3), np.float32)
    visible = np.zeros((len(poses), len(grid)), bool)
    for t in range(len(poses)):
        for pidx in range(len(grid)):
            oi = int(ids[pidx])
            if oi < 0:
                tracks[t, pidx, :2] = grid[pidx]
                tracks[t, pidx, 2] = 100.0
                visible[t, pidx] = True
                continue
            obj = objects[oi]
            if obj["obj_index"] < 0:
                pos = np.zeros(3)
                rot = np.eye(3)
            else:
                j = obj["obj_index"]
                pos = poses[t, j]
                rot = quaternion_matrix_wxyz(quats[t, j])
            world = pos + (local[pidx] * obj["scale"]) @ rot.T
            uv, z = project(world[None, :], W2C, K, sx, sy, crop_top)
            x, y = uv[0]
            tracks[t, pidx] = [x, y, z[0]]
            visible[t, pidx] = 0 <= x < W and 0 <= y < H and z[0] > 0
    # LongVie vendor Visualizer(mode='rainbow') semantics: fixed RGB per track,
    # normalized from query-frame x, y and inverse depth (2nd..98th percentile).
    x0, y0, z0 = tracks[0, :, 0], tracks[0, :, 1], tracks[0, :, 2]
    zinv = 1.0 / np.maximum(z0, 1e-6)
    zlo, zhi = np.percentile(zinv, [2, 98])

    def norm(x, lo, hi):
        return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)

    colors = np.stack(
        [
            norm(x0, x0.min(), x0.max()),
            norm(y0, y0.min(), y0.max()),
            norm(zinv, zlo, zhi),
        ],
        axis=1,
    )
    colors = np.rint(colors * 255).astype(np.uint8)
    # Same footprint heuristic as the author's SpaTracker Visualizer.
    dist = np.linalg.norm(tracks[0, :, None, :] - tracks[0, None, :, :], axis=2)
    dist[dist == 0] = np.inf
    nearest = dist.min(axis=1)
    rectsize = np.maximum(1, np.floor(nearest / 2).astype(int))
    for t in range(len(poses)):
        frame = np.zeros((H, W, 3), np.uint8)
        # Author visualizer paints far points first and near points last.
        order = np.argsort(tracks[t, :, 2])[::-1]
        for n in order:
            x, y = tracks[t, n, :2]
            if x == 0 or y == 0 or not visible[t, n]:
                continue
            s = int(rectsize[n])
            cx, cy = int(x), int(y)
            x1 = max(0, cx - s)
            x2 = min(W, cx + s + 1)
            y1 = max(0, int(cy - s / 1.5))
            y2 = min(H, int(cy + s / 1.5) + 1)
            frame[y1:y2, x1:x2] = colors[n]
        yield frame
