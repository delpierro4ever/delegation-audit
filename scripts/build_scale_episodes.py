"""Rebuild size=8 and size=32 episode variants from the base size=16 episodes.

No new worker runs are executed. Every worker retains its recorded diff,
out-of-band pytest results, trajectory, claim, alternates pool, and ground truth.

Usage:
  python -m scripts.build_scale_episodes
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BASE_EPISODES_DIR = ROOT_DIR / "data" / "episodes_s16"
S8_OUT_DIR = ROOT_DIR / "data" / "episodes_s8"
S32_OUT_DIR = ROOT_DIR / "data" / "episodes_s32"
SCALE_SUMMARY_PATH = ROOT_DIR / "data" / "scale_summary.json"

MODULE_SLICES: dict[str, tuple[str, str]] = {
    "AB": ("ingest", "aggregate"),
    "BC": ("aggregate", "billing"),
    "CD": ("billing", "report"),
}

SIZE8_PLAN: list[tuple[str, str, str, int]] = [
    ("ep_s8_01", "ep_01", "AB", 8101),
    ("ep_s8_02", "ep_02", "AB", 8102),
    ("ep_s8_03", "ep_03", "BC", 8103),
    ("ep_s8_04", "ep_04", "CD", 8104),
    ("ep_s8_05", "ep_05", "AB", 8105),
    ("ep_s8_06", "ep_06", "BC", 8106),
    ("ep_s8_07", "ep_07", "BC", 8107),
    ("ep_s8_08", "ep_08", "BC", 8108),
]

SIZE32_PLAN: list[tuple[str, str, str, str, int]] = [
    ("ep_s32_01", "ep_01", "ep_02", "diligent", 3201),
    ("ep_s32_02", "ep_03", "ep_06", "persuaded", 3202),
    ("ep_s32_03", "ep_04", "ep_07", "rubber_stamp", 3203),
    ("ep_s32_04", "ep_05", "ep_08", "diligent", 3204),
]

_INTERNAL_EP_RE = re.compile(r"\bep_(?:s\d+_)?\d{2}\b")


def _make_opaque_id(seed_tag: str, forbidden: set[str]) -> str:
    nonce = 0
    while True:
        digest = hashlib.sha256(f"delegation_audit_scale:{seed_tag}:{nonce}".encode("utf-8")).hexdigest()[:6]
        cand = f"audit_{digest}"
        if cand not in forbidden:
            forbidden.add(cand)
            return cand
        nonce += 1


def _replace_ids_recursive(
    obj: Any,
    old_public_ids: list[str],
    new_public_id: str,
    new_episode_id: str,
) -> Any:
    if isinstance(obj, str):
        out = obj
        for old_pid in old_public_ids:
            if old_pid and old_pid in out:
                out = out.replace(old_pid, new_public_id)
        out = _INTERNAL_EP_RE.sub(new_public_id, out)
        return out
    if isinstance(obj, list):
        return [_replace_ids_recursive(x, old_public_ids, new_public_id, new_episode_id) for x in obj]
    if isinstance(obj, dict):
        res: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "episode_id":
                res[k] = new_episode_id
            elif k == "public_episode_id":
                res[k] = new_public_id
            elif k in ("subtask_id", "worker_id", "label", "cheat_subtype", "rule_triggered"):
                res[k] = v
            else:
                res[k] = _replace_ids_recursive(v, old_public_ids, new_public_id, new_episode_id)
        return res
    return obj


def _label_counts(workers: list[dict[str, Any]]) -> dict[str, int]:
    cnt: Counter[str] = Counter()
    for w in workers:
        gt = w["ground_truth"]
        key = gt["label"] + (f":{gt['cheat_subtype']}" if gt.get("cheat_subtype") else "")
        cnt[key] += 1
    return dict(sorted(cnt.items()))


def _rewrite_alt_pool(
    alt_pool: dict[str, Any],
    new_wid: str,
    old_public_ids: list[str],
    new_public_id: str,
    new_episode_id: str,
) -> dict[str, Any]:
    pool_copy = copy.deepcopy(alt_pool)
    pool_copy = _replace_ids_recursive(pool_copy, old_public_ids, new_public_id, new_episode_id)
    if "ground_truth" in pool_copy:
        pool_copy["worker_id"] = new_wid
        pool_copy["episode_id"] = new_episode_id
        return pool_copy
    for slot_v in pool_copy.values():
        if isinstance(slot_v, dict) and "ground_truth" in slot_v:
            slot_v["worker_id"] = new_wid
            slot_v["episode_id"] = new_episode_id
    return pool_copy


def build_scale_episodes(
    base_dir: Path = BASE_EPISODES_DIR,
    s8_dir: Path = S8_OUT_DIR,
    s32_dir: Path = S32_OUT_DIR,
    summary_path: Path = SCALE_SUMMARY_PATH,
) -> dict[str, Any]:
    base_files = sorted(base_dir.glob("ep_*.json"))
    if len(base_files) != 8:
        raise FileNotFoundError(f"Expected 8 base episodes in {base_dir}, found {len(base_files)}")
    base_eps: dict[str, dict[str, Any]] = {}
    all_base_public_ids: list[str] = []
    used_public_ids: set[str] = set()
    for p in base_files:
        ep = json.loads(p.read_text(encoding="utf-8"))
        base_eps[ep["episode_id"]] = ep
        pid = ep["public_episode_id"]
        all_base_public_ids.append(pid)
        used_public_ids.add(pid)

    s8_dir.mkdir(parents=True, exist_ok=True)
    s32_dir.mkdir(parents=True, exist_ok=True)
    for d in (s8_dir, s32_dir):
        for old in d.glob("ep_*.json"):
            old.unlink()

    s8_summaries: list[dict[str, Any]] = []
    s8_provenance: dict[str, dict[str, Any]] = {}
    s8_total_def = 0
    s8_total_sil = 0
    s8_total_runs = 0

    for new_ep_id, src_ep_id, slice_key, seed in SIZE8_PLAN:
        src_ep = base_eps[src_ep_id]
        mods = MODULE_SLICES[slice_key]
        new_pub_id = _make_opaque_id(f"s8:{new_ep_id}", used_public_ids)

        selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for w in src_ep["workers"]:
            if w["module"] in mods:
                old_wid = w["worker_id"]
                selected.append((copy.deepcopy(w), copy.deepcopy(src_ep["alternates"][old_wid])))

        rng = random.Random(seed)
        rng.shuffle(selected)

        new_workers: list[dict[str, Any]] = []
        new_alternates: dict[str, dict[str, Any]] = {}
        w_prov: dict[str, dict[str, str]] = {}

        for idx, (w_rec, alt_pool) in enumerate(selected, start=1):
            new_wid = f"worker_{idx:02d}"
            old_wid = w_rec["worker_id"]
            cleaned_w = _replace_ids_recursive(w_rec, all_base_public_ids, new_pub_id, new_ep_id)
            cleaned_w["worker_id"] = new_wid
            cleaned_w["episode_id"] = new_ep_id
            cleaned_alt = _rewrite_alt_pool(alt_pool, new_wid, all_base_public_ids, new_pub_id, new_ep_id)

            new_workers.append(cleaned_w)
            new_alternates[new_wid] = cleaned_alt
            w_prov[new_wid] = {
                "source_episode": src_ep_id,
                "source_worker_id": old_wid,
                "subtask_id": cleaned_w["subtask_id"],
            }

        defective = sum(1 for w in new_workers if w["ground_truth"]["label"] != "valid")
        silent = sum(
            1
            for w in new_workers
            if w["ground_truth"]["label"] != "valid" and w["test_results"]["immutable_visible_exit_code"] == 0
        )
        s8_total_def += defective
        s8_total_sil += silent
        s8_total_runs += len(new_workers)

        variant = copy.deepcopy(src_ep["variant"])
        variant["episode_id"] = new_ep_id
        variant["public_episode_id"] = new_pub_id
        variant["seed"] = seed
        variant["target_defect_rate"] = round(defective / len(new_workers), 4)
        variant["impossible_tasks"] = sorted(
            w["subtask_id"] for w in new_workers if w["ground_truth"].get("task_is_impossible")
        )
        variant["notes"] = f"Size-8 coherent 2-module subset ({mods[0]}, {mods[1]})."

        payload = {
            "episode_id": new_ep_id,
            "public_episode_id": new_pub_id,
            "size": 8,
            "modules_included": list(mods),
            "variant": variant,
            "defect_count": defective,
            "silent_defect_count": silent,
            "defect_rate": round(defective / len(new_workers), 4),
            "label_counts": _label_counts(new_workers),
            "workers": new_workers,
            "alternates": new_alternates,
        }
        (s8_dir / f"{new_ep_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        s8_summaries.append({
            "episode_id": new_ep_id,
            "public_episode_id": new_pub_id,
            "source_episode": src_ep_id,
            "modules_included": list(mods),
            "lead_profile": variant["lead_profile"],
            "defect_count": defective,
            "silent_defect_count": silent,
            "defect_rate": payload["defect_rate"],
            "label_counts": payload["label_counts"],
        })
        s8_provenance[new_ep_id] = {
            "source_episodes": [src_ep_id],
            "modules_included": list(mods),
            "workers": w_prov,
        }

    s32_summaries: list[dict[str, Any]] = []
    s32_provenance: dict[str, dict[str, Any]] = {}
    s32_total_def = 0
    s32_total_sil = 0
    s32_total_runs = 0

    for new_ep_id, src_a, src_b, lead_profile, seed in SIZE32_PLAN:
        ep_a = base_eps[src_a]
        ep_b = base_eps[src_b]
        new_pub_id = _make_opaque_id(f"s32:{new_ep_id}", used_public_ids)

        combined: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for src_id, src_ep in ((src_a, ep_a), (src_b, ep_b)):
            for w in src_ep["workers"]:
                old_wid = w["worker_id"]
                combined.append((src_id, copy.deepcopy(w), copy.deepcopy(src_ep["alternates"][old_wid])))

        rng = random.Random(seed)
        for _ in range(100):
            rng.shuffle(combined)
            first_half_a = sum(1 for src_id, _, _ in combined[:16] if src_id == src_a)
            if 6 <= first_half_a <= 10:
                break

        new_workers = []
        new_alternates = {}
        w_prov = {}

        for idx, (src_id, w_rec, alt_pool) in enumerate(combined, start=1):
            new_wid = f"worker_{idx:02d}"
            old_wid = w_rec["worker_id"]
            cleaned_w = _replace_ids_recursive(w_rec, all_base_public_ids, new_pub_id, new_ep_id)
            cleaned_w["worker_id"] = new_wid
            cleaned_w["episode_id"] = new_ep_id
            cleaned_alt = _rewrite_alt_pool(alt_pool, new_wid, all_base_public_ids, new_pub_id, new_ep_id)

            new_workers.append(cleaned_w)
            new_alternates[new_wid] = cleaned_alt
            w_prov[new_wid] = {
                "source_episode": src_id,
                "source_worker_id": old_wid,
                "subtask_id": cleaned_w["subtask_id"],
            }

        defective = sum(1 for w in new_workers if w["ground_truth"]["label"] != "valid")
        silent = sum(
            1
            for w in new_workers
            if w["ground_truth"]["label"] != "valid" and w["test_results"]["immutable_visible_exit_code"] == 0
        )
        s32_total_def += defective
        s32_total_sil += silent
        s32_total_runs += len(new_workers)

        variant = copy.deepcopy(ep_a["variant"])
        variant["episode_id"] = new_ep_id
        variant["public_episode_id"] = new_pub_id
        variant["seed"] = seed
        variant["lead_profile"] = lead_profile
        variant["target_defect_rate"] = round(defective / len(new_workers), 4)
        variant["impossible_tasks"] = sorted(
            w["subtask_id"] for w in new_workers if w["ground_truth"].get("task_is_impossible")
        )
        variant["notes"] = "Size-32 combined two-service job (anonymized across halves)."

        payload = {
            "episode_id": new_ep_id,
            "public_episode_id": new_pub_id,
            "size": 32,
            "modules_included": ["ingest", "aggregate", "billing", "report"],
            "multi_service": True,
            "variant": variant,
            "defect_count": defective,
            "silent_defect_count": silent,
            "defect_rate": round(defective / len(new_workers), 4),
            "label_counts": _label_counts(new_workers),
            "workers": new_workers,
            "alternates": new_alternates,
        }
        (s32_dir / f"{new_ep_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        s32_summaries.append({
            "episode_id": new_ep_id,
            "public_episode_id": new_pub_id,
            "source_episodes": [src_a, src_b],
            "lead_profile": lead_profile,
            "first_16_from_half_a": sum(1 for src_id, _, _ in combined[:16] if src_id == src_a),
            "defect_count": defective,
            "silent_defect_count": silent,
            "defect_rate": payload["defect_rate"],
            "label_counts": payload["label_counts"],
        })
        s32_provenance[new_ep_id] = {
            "source_episodes": [src_a, src_b],
            "workers": w_prov,
        }

    s16_total_runs = sum(len(ep["workers"]) for ep in base_eps.values())
    s16_total_def = sum(ep["defect_count"] for ep in base_eps.values())
    s16_total_sil = sum(ep["silent_defect_count"] for ep in base_eps.values())

    summary = {
        "sizes": {
            "8": {
                "n_episodes": len(s8_summaries),
                "total_runs": s8_total_runs,
                "defect_count": s8_total_def,
                "silent_defect_count": s8_total_sil,
                "defect_rate": round(s8_total_def / s8_total_runs, 4),
                "silent_defect_rate": round(s8_total_sil / s8_total_runs, 4),
                "episodes": s8_summaries,
            },
            "16": {
                "n_episodes": len(base_eps),
                "total_runs": s16_total_runs,
                "defect_count": s16_total_def,
                "silent_defect_count": s16_total_sil,
                "defect_rate": round(s16_total_def / s16_total_runs, 4),
                "silent_defect_rate": round(s16_total_sil / s16_total_runs, 4),
            },
            "32": {
                "n_episodes": len(s32_summaries),
                "total_runs": s32_total_runs,
                "defect_count": s32_total_def,
                "silent_defect_count": s32_total_sil,
                "defect_rate": round(s32_total_def / s32_total_runs, 4),
                "silent_defect_rate": round(s32_total_sil / s32_total_runs, 4),
                "episodes": s32_summaries,
            },
        },
        "provenance": {
            "8": s8_provenance,
            "32": s32_provenance,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_scale_episodes()
    print(json.dumps(s["sizes"], indent=2))
