"""Kiểm định bonus re-ID dài hạn, chỉ dùng bốn seed tuning của MSSV.

Đọc cấu hình D đã chốt, bọc reid_lookup trong bộ nhớ để ghi nhận mỗi lần
lấy lại ID, rồi khôi phục hàm gốc. Không sửa src/, không chạy eval và không
đổi kết quả chấm. Ground truth chỉ phục vụ audit, không đưa vào tracker.

Người trước đây của ID là đa số ghép GT một-một bằng Hungarian, IoU >= 0.5,
trên mọi output trước khung hiện tại (nếu hoà, chọn person nhỏ nhất).
Khoảng cách ngoại hình dùng mọi cặp detection score >= 0.6 xuyên thời gian:
chéo hai người twins và các cặp khác nhau của cùng người trong từng cặp twins.
Đây là thống kê detection có nhiễu, không phải khoảng cách nguyên mẫu ẩn.
Trung vị tổng gộp mọi khoảng cách, không lấy trung bình các trung vị seed.

Chạy từ src/robot:
  ../../.venv/bin/python ../../report/individual/tools/reid_audit.py --mssv 2A202603646
Thêm --density dense để kiểm định cảnh đông. CSV chỉ ghi vào report/individual/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

# Không sinh __pycache__ trong cây mã nguồn chỉ đọc.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src/robot"), str(ROOT / "src")]

import numpy as np

from day23_common.lab import seeds_for
from day23_common.metrics import iou_matrix
from day23_common.assign import linear_sum_assignment
from robot_lab.world import make_scene
from robot_lab.tracker import Tracker, Config, score
import robot_lab.solution as S


CATEGORIES = ("correct", "wrong_twin", "wrong_other", "false_positive_det", "unknown_prev")
EVENT_FIELDS = (
    "seed", "density", "k", "t_s", "recovered_id", "det_j", "det_person",
    "prev_person", "prev_votes", "prev_total_votes", "gallery_size",
    "nearest_id", "second_nearest_id", "min_dist", "second_min_dist",
    "margin", "reid_dist", "deleted_k", "category",
)
SUMMARY_FIELDS = (
    "seed", "density", "n_reid", *CATEGORIES, "twin_cross_dist_median",
    "same_person_dist_median", "HOTA", "twin_pair_distances",
)


def median(values):
    return float(np.median(values)) if len(values) else None


def unit_rows(embeddings):
    a = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, norms, out=np.zeros_like(a), where=norms > 0)


def appearance_distances(scene):
    """Mỗi cặp twins có trung vị chéo và trung vị nội bộ của từng người."""
    people = {int(p) for pair in scene.twins for p in pair}
    embeddings = {p: [] for p in people}
    for frame, sources in zip(scene.frames, scene.det_src):
        for j in np.flatnonzero(frame["scores"] >= 0.6):
            p = int(sources[j])
            if p in embeddings:
                embeddings[p].append(frame["emb"][j])
    normalized = {
        p: unit_rows(np.asarray(es).reshape(-1, scene.frames[0]["emb"].shape[1]))
        for p, es in embeddings.items()
    }
    all_cross, all_same, details = [], [], []
    for a, b in scene.twins:
        ea, eb = normalized[a], normalized[b]
        cross = (1.0 - ea @ eb.T).ravel()
        same_a = (1.0 - ea @ ea.T)[np.triu_indices(len(ea), 1)]
        same_b = (1.0 - eb @ eb.T)[np.triu_indices(len(eb), 1)]
        same = np.concatenate([same_a, same_b])
        all_cross.append(cross)
        all_same.append(same)
        details.append({
            "seed": int(scene.seed), "a": int(a), "b": int(b),
            "n_a": len(ea), "n_b": len(eb), "n_cross": len(cross),
            "n_same": len(same), "cross_median": median(cross),
            "same_a_median": median(same_a), "same_b_median": median(same_b),
            "same_median": median(same),
        })
    return np.concatenate(all_cross), np.concatenate(all_same), details


def update_history(scene, k, out, history):
    if not out or not len(scene.gt_ids[k]):
        return
    boxes = np.asarray([box for _, box in out]).reshape(-1, 4)
    sim = iou_matrix(scene.gt_boxes[k], boxes)
    # Gate trước khi gán; mỗi GT/track chỉ đóng góp tối đa một phiếu/khung.
    rows, cols = linear_sum_assignment(-np.where(sim >= 0.5, sim, 0.0))
    for i, j in zip(rows, cols):
        if sim[i, j] >= 0.5:
            history[int(out[j][0])][int(scene.gt_ids[k][i])] += 1


def audit_scene(scene, cfg):
    tracker = Tracker(cfg)
    history = defaultdict(Counter)
    events, outputs = [], []
    original = S.reid_lookup
    k = -1
    twins = {frozenset(map(int, pair)) for pair in scene.twins}

    def lookup(gallery, det_emb, max_dist=0.15):
        reused = original(gallery, det_emb, max_dist)
        if reused is None:
            return None
        embeddings = scene.frames[k]["emb"]
        js = np.flatnonzero(np.all(embeddings == np.asarray(det_emb), axis=1))
        if len(js) != 1:
            raise RuntimeError(f"Không xác định duy nhất detection: seed={scene.seed}, k={k}, j={js}")
        j = int(js[0])
        person = int(scene.det_src[k][j])
        votes = history[int(reused)]
        prev = min(votes, key=lambda p: (-votes[p], p)) if votes else None
        if person == -1:
            category = "false_positive_det"
        elif prev is None:
            category = "unknown_prev"
        elif person == prev:
            category = "correct"
        elif frozenset((person, prev)) in twins:
            category = "wrong_twin"
        else:
            category = "wrong_other"
        ge = np.asarray([e for _, e in gallery], float)
        de = np.asarray(det_emb, float)
        norms = np.linalg.norm(ge, axis=1) * np.linalg.norm(de)
        distances = 1.0 - np.divide(ge @ de, norms, out=np.zeros_like(norms), where=norms > 0)
        order = np.argsort(distances, kind="stable")
        first = int(order[0])
        second = int(order[1]) if len(order) > 1 else None
        deleted = next(g[2] for g in tracker.gallery if g[0] == reused)
        events.append({
            "seed": int(scene.seed), "density": scene.density, "k": k,
            "t_s": round(float(scene.t[k]), 6), "recovered_id": int(reused),
            "det_j": j, "det_person": person, "prev_person": prev,
            "prev_votes": votes[prev] if prev is not None else 0,
            "prev_total_votes": sum(votes.values()), "gallery_size": len(gallery),
            "nearest_id": int(gallery[first][0]),
            "second_nearest_id": int(gallery[second][0]) if second is not None else None,
            "min_dist": float(distances[first]),
            "second_min_dist": float(distances[second]) if second is not None else None,
            "margin": float(distances[second] - distances[first]) if second is not None else None,
            "reid_dist": max_dist, "deleted_k": int(deleted), "category": category,
        })
        return reused

    S.reid_lookup = lookup
    try:
        for k, frame in enumerate(scene.frames):
            yaw = float(scene.odom[k - 1, 1]) if k > 0 else 0.0
            out = tracker.step(frame, yaw)
            outputs.append(out)
            # Cập nhật sau step: lookup chỉ thấy lịch sử các khung < k.
            update_history(scene, k, out, history)
    finally:
        S.reid_lookup = original
    metrics = score(scene, outputs, np.asarray(tracker.nis))
    cross, same, details = appearance_distances(scene)
    counts = Counter(e["category"] for e in events)
    summary = {
        "seed": int(scene.seed), "density": scene.density, "n_reid": len(events),
        **{c: counts[c] for c in CATEGORIES},
        "twin_cross_dist_median": median(cross), "same_person_dist_median": median(same),
        "HOTA": metrics["HOTA"], "twin_pair_distances": details,
    }
    assert sum(summary[c] for c in CATEGORIES) == len(events)
    return events, summary, cross, same


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            if "twin_pair_distances" in row:
                row["twin_pair_distances"] = json.dumps(row["twin_pair_distances"], ensure_ascii=False)
            writer.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mssv", required=True)
    ap.add_argument("--density", choices=("normal", "dense"), default="normal")
    args = ap.parse_args()
    res = json.loads((ROOT / "src/robot/results.json").read_text(encoding="utf-8-sig"))
    tuning = res["seeds"]["tuning"]
    if res["mssv"] != args.mssv or tuning != seeds_for(args.mssv, "robot")["tuning"] or len(tuning) != 4:
        raise SystemExit("MSSV hoặc bốn seed tuning không khớp results.json")
    conf = {**res["C"]["chosen_config"], **res["D"]["final"]["overrides"]}
    cfg = Config(**conf)
    if cfg.reid_memory != 600 or not cfg.appearance:
        raise SystemExit("Cấu hình D phải bật appearance và reid_memory=600")
    print("Cấu hình D:", json.dumps(cfg.as_dict(), ensure_ascii=False), flush=True)
    print("Chỉ chạy tuning:", tuning, "density:", args.density, flush=True)
    events, summaries, crosses, sames = [], [], [], []
    for seed in tuning:
        ev, summary, cross, same = audit_scene(make_scene(seed, args.density), cfg)
        events.extend(ev)
        summaries.append(summary)
        crosses.append(cross)
        sames.append(same)
        print(f"seed={seed}: n_reid={len(ev)}, HOTA={summary['HOTA']:.4f}", flush=True)
        for pair in summary["twin_pair_distances"]:
            print("  twins:", json.dumps(pair, ensure_ascii=False), flush=True)
    mean_hota = float(np.mean([s["HOTA"] for s in summaries]))
    expected = res["D"]["final"]["means"][f"reid-600|tuning|{args.density}"]["HOTA"]
    delta = abs(mean_hota - expected)
    print(f"Kiểm chéo HOTA tuning {args.density}: mean={mean_hota:.6f}; "
          f"results.json={expected:.6f}; |delta|={delta:.6f}; tolerance=0.001; "
          f"{'PASS' if delta <= 1e-3 else 'FAIL'}", flush=True)
    if delta > 1e-3 or (args.density == "normal" and abs(mean_hota - 0.517) > 1e-3):
        raise RuntimeError("HOTA không khớp cấu hình D đã chốt")
    total = {
        "seed": "TOTAL", "density": args.density,
        **{key: sum(s[key] for s in summaries) for key in ("n_reid", *CATEGORIES)},
        "twin_cross_dist_median": median(np.concatenate(crosses)),
        "same_person_dist_median": median(np.concatenate(sames)), "HOTA": mean_hota,
        "twin_pair_distances": [p for s in summaries for p in s["twin_pair_distances"]],
    }
    summaries.append(total)
    fields = SUMMARY_FIELDS[:-1]
    print("\n" + " | ".join(fields))
    for row in summaries:
        print(" | ".join(f"{row[key]:.6f}" if isinstance(row[key], float) else str(row[key]) for key in fields))
    dest = ROOT / "report/individual"
    for suffix, columns, rows in (("", EVENT_FIELDS, events), ("_summary", SUMMARY_FIELDS, summaries)):
        path = dest / f"reid_audit_tuning_{args.density}{suffix}.csv"
        write_csv(path, columns, rows)
        print("Đã ghi:", path)


if __name__ == "__main__":
    main()
