"""M11 read-only recheck of the 21 synthetic banks (7 previous-work families x 3 seeds) on the GPU host.

    cd <scratch tree> && CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -B tools/m11_bank_recheck.py \
        --out ~/workdir/m11_qual/bank_recheck.json

Uses the frozen M10 resolution path (gpatbench/downstream/science_banks.resolve_bank with verify_pixels=True: every
output file hashed by its family reader, manifest SHA256 equal to the audited value) and compares each manifest
SHA256, valid-output count and failure count with the M10 launch authority's bank binding. Reads bank files only;
writes only --out.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def manifest_only(a) -> int:
    import hashlib
    from gpatbench.downstream import science_banks as SB
    auth = json.loads((ROOT / "configs/amendments/m10_resnet18_science_launch_authority.yaml").read_text())
    res = {"record": "M11_BANK_MANIFEST_RECHECK", "mode": "manifest_only", "banks": {}, "family_closures": {}}
    for g, fam in auth["bank_families"].items():
        res["family_closures"][g] = hashlib.sha256((ROOT / fam["closure"]).read_bytes()).hexdigest() == fam["closure_sha256"]
        for s, want in fam["banks"].items():
            try:
                b = SB.bank_binding(ROOT, g, int(s))
                d = Path(b["path"])
                cands = [d / "bank_manifest.parquet", d / "bank_manifest.jsonl"]
                mf = [c for c in cands if c.is_file()]
                h = hashlib.sha256(mf[0].read_bytes()).hexdigest() if len(mf) == 1 else None
                res["banks"][f"{g}|{s}"] = {"ok": h == want == b["manifest_sha256"], "manifest": str(mf[0]) if mf else None,
                                           "sha256": h, "expected": want}
            except Exception as e:                                  # noqa: BLE001
                res["banks"][f"{g}|{s}"] = {"ok": False, "error": repr(e)}
    n = sum(v["ok"] for v in res["banks"].values())
    res["banks_verified"] = n
    ok = n == 21 and len(res["banks"]) == 21 and all(res["family_closures"].values()) and len(res["family_closures"]) == 7
    res["status"] = "ALL_21_BANK_MANIFESTS_UNCHANGED" if ok else f"BANK_MANIFEST_RECHECK_FAILED_{n}_OF_21"
    Path(os.path.expanduser(a.out)).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": res["status"]}))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest-only", action="store_true",
                    help="hash each bank's manifest file only (bank_manifest.parquet / bank_manifest.jsonl) and check "
                         "the family closures; no per-image re-read")
    a = ap.parse_args(argv)
    if a.manifest_only:
        return manifest_only(a)
    from gpatbench.downstream import science_banks as SB
    auth = json.loads((ROOT / "configs/amendments/m10_resnet18_science_launch_authority.yaml").read_text())
    res = {"record": "M11_BANK_RECHECK", "banks": {}}
    for g, fam in auth["bank_families"].items():
        for s, want in fam["banks"].items():
            t = time.time()
            try:
                rb = SB.resolve_bank(ROOT, g, int(s), verify_pixels=True)
                b = rb["binding"]
                ok = b["manifest_sha256"] == want and len(rb["samples"]) == 8838 and len(rb["failures"]) == 0
                res["banks"][f"{g}|{s}"] = {"ok": ok, "manifest_sha256": b["manifest_sha256"], "expected": want,
                                           "outputs": len(rb["samples"]), "failures": len(rb["failures"]),
                                           "samples_sha256": rb["samples_sha256"], "reader": rb["reader"],
                                           "seconds": round(time.time() - t, 1)}
            except Exception as e:                                  # noqa: BLE001
                res["banks"][f"{g}|{s}"] = {"ok": False, "error": repr(e)}
            print(g, s, res["banks"][f"{g}|{s}"].get("ok"), file=sys.stderr)
    n = sum(v["ok"] for v in res["banks"].values())
    res["banks_verified"] = n
    res["status"] = "ALL_21_BANKS_UNCHANGED" if n == 21 and len(res["banks"]) == 21 else f"BANK_RECHECK_FAILED_{n}_OF_21"
    Path(os.path.expanduser(a.out)).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": res["status"]}))
    return 0 if n == 21 else 1


if __name__ == "__main__":
    raise SystemExit(main())
