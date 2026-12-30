#!/usr/bin/env python3
"""HY-Motion 1.0 outputs (SMPL-H axis-angle, 30 fps, Y-up) -> Unitree G1 SONIC references (50 Hz).

Per sample:
  1. forward kinematics of HY-Motion's own skeleton (wooden model j_template + kintree; root joint at
     j0 + trans, children p_i = p_parent + R_parent (j_i - j_parent)), first 22 body joints
  2. Y-up -> Z-up (x, y, z) -> (x, -z, y); the human is put on the ground by its lowest foot joint
  3. GMR (smplx_to_g1 IK config) frame by frame, a fresh retargeter per motion -> G1 qpos at 30 fps
  4. resample to 50 Hz (linear for positions/joints, slerp for the root)
  5. robot ground alignment: the clip's lowest ankle height is set to the value measured on AMASS
     references, so the conversion itself adds no float or penetration
  6. SONIC reference CSVs + index.jsonl rows for scripts/10_label.py
Usage: bin/bl scripts/gen/hy_to_g1.py --hy-dir <local_infer output> --prompts data/gen/v1/prompts_v1.jsonl --out data/gen/v1/g1
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from borderline import paths
from borderline.io import read_jsonl, write_jsonl, write_reference_from_qpos

WOODEN = paths.HYMOTION_ROOT / "scripts/gradio/static/assets/dump_wooden"
HY_FPS, OUT_FPS = 30.0, 50.0
BODY = ["Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot",
        "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist"]
Y2Z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def gmr_name(n: str) -> str:
    return n.replace("L_", "left_").replace("R_", "right_").lower()


def wooden():
    j = np.frombuffer((WOODEN / "j_template.bin").read_bytes(), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    v = np.frombuffer((WOODEN / "v_template.bin").read_bytes(), dtype=np.float32).reshape(-1, 3)
    parents = np.frombuffer((WOODEN / "kintree.bin").read_bytes(), dtype=np.int32)
    return j, parents, float(v[:, 1].min())


def fk(poses: np.ndarray, trans: np.ndarray):
    """-> global positions (T, 22, 3) and rotations (T, 22, 3, 3), Y-up world."""
    j, parents, _ = wooden()
    T = len(poses)
    loc = R.from_rotvec(poses.reshape(T, -1, 3)[:, :22].reshape(-1, 3)).as_matrix().reshape(T, 22, 3, 3)
    G = np.zeros((T, 22, 3, 3))
    P = np.zeros((T, 22, 3))
    for i in range(22):
        if i == 0:
            G[:, 0], P[:, 0] = loc[:, 0], j[0] + trans
        else:
            p = parents[i]
            G[:, i] = G[:, p] @ loc[:, i]
            P[:, i] = P[:, p] + np.einsum("tab,b->ta", G[:, p], j[i] - j[p])
    return P, G


def human_frames(npz: Path) -> tuple[list[dict], float]:
    d = np.load(npz)
    P, G = fk(d["poses"].astype(np.float64), d["trans"].astype(np.float64))
    P = P @ Y2Z.T
    G = np.einsum("ab,tjbc->tjac", Y2Z, G)
    j, _, min_v = wooden()
    foot_h = float(min(j[10, 1], j[11, 1]) - min_v)  # foot joint height above the sole in the rest pose
    feet = P[:, [BODY.index("L_Foot"), BODY.index("R_Foot"), BODY.index("L_Ankle"), BODY.index("R_Ankle")], 2]
    P[..., 2] -= float(np.quantile(feet.min(axis=1), 0.02)) - foot_h
    height = float(j[15, 1] - min_v) + 0.1
    quats = R.from_matrix(G.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(len(P), 22, 4)
    frames = [{gmr_name(n): [P[t, k], quats[t, k]] for k, n in enumerate(BODY)} for t in range(len(P))]
    return frames, height


def ankle_reference_height() -> float:
    """Median over AMASS consensus references of the clip's lowest ankle-link height (2nd percentile)."""
    import mujoco

    from borderline import pools
    from borderline.io import load_ref

    model = mujoco.MjModel.from_xml_path(str(paths.G1_XML))
    data = mujoco.MjData(model)
    ids = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    vals = []
    refs = [r for r in pools.motions().values() if r["pool"] == "amass" and r["tier"] == "C"][:40]
    for r in refs:
        pos, quat, qm = load_ref(Path(r["reference_dir"]))
        z = []
        for t in range(0, len(qm), 5):
            data.qpos[:3], data.qpos[3:7], data.qpos[7:] = pos[t], quat[t], qm[t]
            mujoco.mj_kinematics(model, data)
            z.append(min(data.xpos[i][2] for i in ids))
        vals.append(np.quantile(z, 0.02))
    return float(np.median(vals))


def robot_lowest_ankle(qpos: np.ndarray) -> float:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(paths.G1_XML))
    data = mujoco.MjData(model)
    ids = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    z = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        z.append(min(data.xpos[i][2] for i in ids))
    return float(np.quantile(z, 0.02))


def resample(qpos: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    t_in = np.arange(len(qpos)) / fps_in
    t_out = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / fps_out)
    lin = np.stack([np.interp(t_out, t_in, qpos[:, c]) for c in list(range(3)) + list(range(7, qpos.shape[1]))], axis=1)
    rot = Slerp(t_in, R.from_quat(qpos[:, 3:7], scalar_first=True))(t_out).as_quat(scalar_first=True)
    return np.c_[lin[:, :3], rot, lin[:, 3:]]


def convert(job: tuple[str, str, str, float]) -> dict:
    npz, out_dir, mid, ankle_z = job
    try:
        frames, height = human_frames(Path(npz))
        from borderline.gmr import retargeter_class

        # A fresh retargeter per motion: GMR's IK warm-starts from its previous solution, so a shared one
        # starts each motion from the last pose of the one before (the cause of tilted references, results 11c).
        ret = retargeter_class()("smplx", "unitree_g1", actual_human_height=height, verbose=False)
        q30 = np.stack([np.asarray(ret.retarget(f), dtype=np.float64) for f in frames])
        q50 = resample(q30, HY_FPS, OUT_FPS)
        q50[:, 2] -= robot_lowest_ankle(q50) - ankle_z
        write_reference_from_qpos(q50, Path(out_dir), Path(npz))
        speed = float(np.abs(np.diff(q50[:, 7:], axis=0)).max() * OUT_FPS)
        return {"motion_id": mid, "ok": True, "frames": len(q50), "duration_s": (len(q50) - 1) / OUT_FPS, "max_joint_speed": speed}
    except Exception as exc:
        return {"motion_id": mid, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hy-dir", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--allow-partial", action="store_true", help="exit 0 even if some conversions fail")
    args = ap.parse_args()
    prompts = {r["idx"]: r for r in read_jsonl(args.prompts)}
    files = sorted(args.hy_dir.rglob("*.npz"))
    if args.limit:
        files = files[: args.limit]
    ankle_z = ankle_reference_height()
    jobs, meta = [], {}
    for f in files:
        m = re.match(r"(\d+)_(\d{3})\.npz$", f.name)  # local_infer names samples <8-digit prompt idx>_<seed slot>.npz
        if not m:
            continue
        idx, seed = f"{int(m.group(1)):04d}", m.group(2)
        mid = f"hy_{idx}_s{seed}"
        jobs.append((str(f), str((args.out / "references" / mid).resolve()), mid, ankle_z))
        meta[mid] = {"prompt_idx": idx, "seed_slot": seed, "source_npz": str(f), **{k: prompts[idx][k] for k in ("category", "text")}}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(convert, jobs, chunksize=1))
    rows = []
    for (npz, ref, mid, _), r in zip(jobs, res):
        rows.append({"motion_id": mid, "pool": args.pool, "subset": meta[mid]["category"], "reference_dir": ref,
                     "status": "ok" if r["ok"] else "error", **meta[mid], **{k: v for k, v in r.items() if k not in ("motion_id", "ok")}})
    failed = [r for r in rows if r["status"] != "ok"]
    write_jsonl(args.out / "index_all.jsonl", rows)
    write_jsonl(args.out / "index.jsonl", [r for r in rows if r["status"] == "ok"])
    write_jsonl(args.out / "conversion_failures.jsonl", failed)  # attrition is reported, never silent (P2-4)
    print(json.dumps({"files": len(files), "ok": len(rows) - len(failed), "failed": len(failed), "ankle_z_ref": round(ankle_z, 4),
                      "errors": [r.get("error") for r in failed][:3]}), flush=True)
    return 1 if failed and not args.allow_partial else 0


if __name__ == "__main__":
    raise SystemExit(main())