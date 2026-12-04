import json
import zipfile
from pathlib import Path

import pandas as pd

ARCHIVE_PATH = Path(r"C:\Users\acer\Downloads\archive.zip")
GALLERY_CSV = Path("phase2c_100_k5_galleries.csv")
TEST_PAIRS_JSON = Path("scratch/referee_repo/data/test_pairs.json")
TRAIN_SET_JSON = Path("scratch/referee_repo/data/train_set.json")
VAL_SET_JSON = Path("scratch/referee_repo/data/val_set.json")
OUT_DIR = Path("verified_targets_v2")
OUT_MANIFEST = Path("results/v2_verified_targets_manifest.csv")


def _extract_rel_key(p: str) -> str:
    p = p.replace("\\", "/")
    for marker in [
        "RealVideo-RealAudio/",
        "RealVideo-FakeAudio/",
        "FakeVideo-RealAudio/",
        "FakeVideo-FakeAudio/",
    ]:
        if marker in p:
            return p[p.index(marker):]
    return p


def _extract_speaker_from_path(p: str) -> str:
    for part in p.replace("\\", "/").split("/"):
        if part.startswith("id") and len(part) == 7 and part[2:].isdigit():
            return part
    return ""


def main():
    gal = pd.read_csv(GALLERY_CSV)
    speakers = sorted(gal["identity"].unique())
    assert len(speakers) == 100

    test_pairs = json.loads(TEST_PAIRS_JSON.read_text(encoding="utf-8"))
    train_set = json.loads(TRAIN_SET_JSON.read_text(encoding="utf-8"))
    val_set = json.loads(VAL_SET_JSON.read_text(encoding="utf-8"))

    test_keys = {_extract_rel_key(x["target_file"]) for x in test_pairs}
    train_keys = {_extract_rel_key(x["file_path"]) for x in train_set}
    val_keys = {_extract_rel_key(x["file_path"]) for x in val_set}

    def split_label(rel_key: str) -> str:
        if rel_key in test_keys:
            return "test"
        if rel_key in val_keys:
            return "val"
        if rel_key in train_keys:
            return "train"
        return "unlisted"

    zf = zipfile.ZipFile(ARCHIVE_PATH, "r")
    all_mp4 = [n for n in zf.namelist() if n.endswith(".mp4")]

    by_spk = {
        s: {
            "RVRA": [],
            "RVFA": [],
            "FVRA": [],
            "FVFA": [],
        }
        for s in speakers
    }
    cat_map = {
        "RealVideo-RealAudio/": "RVRA",
        "RealVideo-FakeAudio/": "RVFA",
        "FakeVideo-RealAudio/": "FVRA",
        "FakeVideo-FakeAudio/": "FVFA",
    }
    for n in sorted(all_mp4):
        spk = _extract_speaker_from_path(n)
        if spk not in by_spk:
            continue
        for marker, ccode in cat_map.items():
            if marker in n:
                by_spk[spk][ccode].append(n)
                break

    def pick_best(candidates):
        scored = []
        for n in candidates:
            rk = _extract_rel_key(n)
            sp = split_label(rk)
            prio = 0 if sp == "test" else (1 if sp == "unlisted" else (2 if sp == "val" else 3))
            scored.append((prio, n, rk, sp))
        scored.sort(key=lambda x: (x[0], x[1]))
        return scored[0]

    rvfa_heldout = []
    rvfa_other = []
    for s in speakers:
        prio, n, rk, sp = pick_best(by_spk[s]["RVFA"])
        if sp == "test":
            rvfa_heldout.append(s)
        else:
            rvfa_other.append(s)

    cat_b_spks = sorted(rvfa_heldout) + sorted(rvfa_other)[: max(0, 33 - len(rvfa_heldout))]
    remaining = [s for s in speakers if s not in set(cat_b_spks)]
    cat_c_spks = []
    cat_d_spks = []
    for idx, s in enumerate(sorted(remaining)):
        if len(cat_c_spks) < 33 and pick_best(by_spk[s]["FVRA"])[3] == "test":
            cat_c_spks.append(s)
        else:
            cat_d_spks.append(s)
    while len(cat_c_spks) < 33:
        cat_c_spks.append(cat_d_spks.pop())

    assigned_cat = {}
    for s in cat_b_spks:
        assigned_cat[s] = ("B", "RVFA")
    for s in cat_c_spks:
        assigned_cat[s] = ("C", "FVRA")
    for s in cat_d_spks:
        assigned_cat[s] = ("D", "FVFA")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_real_arc = set()
    seen_fake_arc = set()

    for idx, s in enumerate(speakers, start=1):
        _, real_arc, real_rk, real_sp = pick_best(by_spk[s]["RVRA"])
        cat_letter, cat_code = assigned_cat[s]
        _, fake_arc, fake_rk, fake_sp = pick_best(by_spk[s][cat_code])

        assert _extract_speaker_from_path(real_arc) == s, f"Real mismatch {s} vs {real_arc}"
        assert _extract_speaker_from_path(fake_arc) == s, f"Fake mismatch {s} vs {fake_arc}"
        assert real_arc not in seen_real_arc, f"Duplicate real {real_arc}"
        assert fake_arc not in seen_fake_arc, f"Duplicate fake {fake_arc}"
        seen_real_arc.add(real_arc)
        seen_fake_arc.add(fake_arc)

        real_local = OUT_DIR / f"T{idx:03d}_REAL_{s}_{Path(real_arc).name}"
        fake_local = OUT_DIR / f"T{idx:03d}_FAKE_{s}_{Path(fake_arc).name}"
        real_local.write_bytes(zf.read(real_arc))
        fake_local.write_bytes(zf.read(fake_arc))

        rows.append({
            "identity_index": idx,
            "identity": s,
            "target_sample_id": f"T{idx:03d}_REAL",
            "target_type": "real",
            "fake_label": 0,
            "target_category": "A",
            "modify_type": "RVRA",
            "referee_split": real_sp,
            "arc_path": real_arc,
            "local_file": real_local.name,
        })
        rows.append({
            "identity_index": idx,
            "identity": s,
            "target_sample_id": f"T{idx:03d}_FAKE",
            "target_type": "fake",
            "fake_label": 1,
            "target_category": cat_letter,
            "modify_type": cat_code,
            "referee_split": fake_sp,
            "arc_path": fake_arc,
            "local_file": fake_local.name,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_MANIFEST, index=False)
    print(f"Extracted {len(out_df)} 100%-speaker-matched unique targets to {OUT_DIR}")
    print("Split breakdown by category:")
    print(out_df.groupby(["target_category", "modify_type", "referee_split"]).size())


if __name__ == "__main__":
    main()
