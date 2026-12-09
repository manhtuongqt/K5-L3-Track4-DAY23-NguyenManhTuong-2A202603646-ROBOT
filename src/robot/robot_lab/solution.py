"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    n = len(x) // 2
    I = np.eye(n)
    sigma = np.broadcast_to(np.asarray(sigma_a, dtype=float), (n,))
    F = np.block([[I, dt * I], [np.zeros((n, n)), I]])
    G = np.vstack([0.5 * dt ** 2 * I, dt * I])
    # Mỗi trục có phương sai gia tốc riêng.
    Q = G @ np.diag(sigma ** 2) @ G.T
    return F @ x, F @ P @ F.T + Q
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    y = z - H @ x
    S = H @ P @ H.T + R
    # Giải hệ chuyển vị để tính gain mà không nghịch đảo S.
    K = np.linalg.solve(S.T, (P @ H.T).T).T
    x_new = x + K @ y
    A = np.eye(len(x)) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    nis = float(y @ np.linalg.solve(S, y))
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    tracks = np.asarray(track_boxes, dtype=float).reshape(-1, 4)
    dets = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    if len(tracks) == 0 or len(dets) == 0:
        return np.empty((len(tracks), len(dets)), dtype=float)
    top_left = np.maximum(tracks[:, None, :2], dets[None, :, :2])
    bottom_right = np.minimum(tracks[:, None, 2:], dets[None, :, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=2)
    track_area = np.prod(np.maximum(tracks[:, 2:] - tracks[:, :2], 0), axis=1)
    det_area = np.prod(np.maximum(dets[:, 2:] - dets[:, :2], 0), axis=1)
    union = track_area[:, None] + det_area[None, :] - intersection
    # Box suy biến có diện tích hợp bằng 0 được xem là IoU bằng 0.
    iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
    return np.where(iou < min_iou, INF_COST, 1.0 - iou)
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    c = np.array(cost, dtype=float, copy=True)
    if method == "hungarian":
        # Gate trước khi tối ưu để không mất cặp hợp lệ.
        c[c > max_cost] = INF_COST
        rows, cols = linear_sum_assignment(c)
        matches = [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] <= max_cost]
    elif method == "greedy":
        matches = []
        while np.isfinite(c).any() and np.min(c) <= max_cost:
            i, j = map(int, np.unravel_index(np.argmin(c), c.shape))
            matches.append((i, j))
            c[i, :], c[:, j] = np.inf, np.inf
    else:
        raise ValueError(f"Unknown association method: {method}")
    matches.sort()
    used_rows, used_cols = {i for i, _ in matches}, {j for _, j in matches}
    return matches, [i for i in range(n) if i not in used_rows], [j for j in range(m) if j not in used_cols]
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if track["state"] == "deleted":
        return track
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        # Tentative mất ngay; confirmed được chờ đến quá max_age.
        if track["state"] == "tentative" or track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    scores = np.asarray(det_scores)
    high_dets = [int(j) for j in np.flatnonzero(scores >= high)]
    low_dets = [int(j) for j in np.flatnonzero((scores >= low) & (scores < high))]
    remaining = [int(i) for i in track_idx]
    matches, unmatched_high = [], high_dets.copy()
    for stage, (dets, gate) in enumerate(((high_dets, max_cost_1), (low_dets, max_cost_2))):
        if not remaining or not dets:
            continue
        pairs, free_tracks, free_dets = associate(cost_fn(remaining, dets), method, gate)
        # Đổi chỉ số ma trận con về chỉ số gốc trước khi bỏ track đã ghép.
        matches.extend((remaining[i], dets[j]) for i, j in pairs)
        remaining = [remaining[i] for i in free_tracks]
        if stage == 0:
            unmatched_high = [dets[j] for j in free_dets]
    return sorted(matches), sorted(remaining), sorted(unmatched_high)
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    iou_c = np.asarray(iou_c, dtype=float)
    if iou_c.size == 0:
        return iou_c.copy()
    d_app = 1.0 - np.asarray(track_emb) @ np.asarray(det_emb).T
    d_app = np.where((d_app > app_thresh) | (iou_c > proximity), 1.0, d_app / 2.0)
    # Ngoại hình không được cứu cặp đã bị gate IoU loại.
    return np.where(iou_c >= INF_COST, INF_COST, np.minimum(iou_c, d_app))
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    emb = np.array(det_emb, dtype=float, copy=True)
    if track_emb is not None:
        emb = alpha * np.asarray(track_emb, dtype=float) + (1.0 - alpha) * emb
    norm = np.linalg.norm(emb)
    # Vector 0 không có hướng; giữ 0 thay vì sinh NaN khi chia.
    return emb / norm if norm > 0 else emb
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    x_new = np.array(x, dtype=float, copy=True)
    p = Hmat @ np.array([x[0], x[1], 1.0])
    # Chia tọa độ thuần nhất trước khi ghi tâm mới.
    x_new[0] = p[0] / p[2]
    x_new[1] = p[1] / p[2]
    return x_new
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    if not gallery:
        return None
    det = np.asarray(det_emb, dtype=float)
    embeddings = np.asarray([emb for _, emb in gallery], dtype=float)
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(det)
    # Chuẩn hoá phòng hờ; vector 0 có độ tương đồng quy ước bằng 0.
    cosine = np.divide(embeddings @ det, norms, out=np.zeros_like(norms), where=norms > 0)
    distances = 1.0 - cosine
    best = int(np.argmin(distances))
    return gallery[best][0] if distances[best] <= max_dist else None
    # <<< BONUS
