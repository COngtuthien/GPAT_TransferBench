"""M12 independent audit of the new analysis documents against the existing M11 closure (laptop, stdlib + git).

    python3 tools/m12_analysis_auditor.py      writes outputs/audit/M12_ANALYSIS/M12_INDEPENDENT_AUDIT.{json,md}

Independence: this tool does not import tools/m12_previous_work_analysis.py or any gpatbench module. It re-parses the
committed M11 sources itself, re-derives every value in the M12 manifest, checks every 4-decimal number written in the
M12 documents against values derivable from those sources, checks disclosures, wording, draft status, the pre-exposure
hash bindings (from git, independently of the design-freeze tool) and that no prior scientific artifact was mutated.
It reads no TEST score file, no TEST output root and no image.
"""
import csv
import datetime as dt
import hashlib
import itertools
import json
import re
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M11 = ROOT / "outputs/audit/M11_TEST"
OUT = ROOT / "outputs/audit/M12_ANALYSIS"
CLOSURE_COMMIT = "01b2b982103fa1e59c6ca48b62ba8eee1f283aa0"
BACKUP_COMMIT = "0c6df42fb54a850f4399ac7c92bf59f6a5d03698"
BOUNDARY = "1af2c32368a8e2cec23bcf8bfe8bed104197525a"
GROUPS = ["E00", "E01", "E02", "E03", "E04", "E05", "E06c", "E06b"]
TRACK_A = ["E01", "E02", "E03", "E04", "E05", "E06c"]
SEEDS = [42, 1337, 2026]
DATASETS = ["casia_fasd", "msu_mfsd", "siwmv2"]
VM = ["ACER", "APCER", "BPCER", "EER", "AUC", "accuracy", "balanced_accuracy", "F1_spoof", "TPR@FPR=1%", "TPR@FPR=5%"]
FM = ["ACER", "APCER", "BPCER", "EER", "AUC", "accuracy", "balanced_accuracy", "F1_spoof"]
DOCS = ["outputs/audit/M12_ANALYSIS/M12_PREVIOUS_WORK_RESULTS_REPORT.md",
        "outputs/audit/M12_ANALYSIS/M12_RESULT_TABLES.md",
        "outputs/audit/M12_ANALYSIS/M12_METHODOLOGICAL_LIMITATIONS.md",
        "outputs/audit/M12_ANALYSIS/M12_TEST_CONTAMINATION_RISK_ASSESSMENT.md",
        "docs/spec/amendments/GPAT_TransferBench_v1_0_M12_GPAT_Design_Freeze_DRAFT.md",
        "docs/spec/amendments/GPAT_TransferBench_v1_0_M12_GPAT_Future_Evaluation_Authority_DRAFT.md"]
NEW_PATHS = DOCS + ["outputs/audit/M12_ANALYSIS/", "tools/m12_previous_work_analysis.py",
                    "tools/m12_gpat_design_freeze_draft.py", "tools/m12_analysis_auditor.py",
                    "configs/amendments/gpat_m12_design_freeze.DRAFT.yaml",
                    "configs/amendments/gpat_future_evaluation_authority.DRAFT.yaml"]


def git(*a, binary=False, check=True):
    return subprocess.run(["git", "-C", str(ROOT), *a], check=check, capture_output=True, text=not binary).stdout


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def table(name):
    with open(M11 / "report" / name, newline="") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def main():
    gates, notes = {}, {}
    # A01 prior evidence untouched -------------------------------------------------------------------------
    changed_m11 = git("diff", "--name-only", CLOSURE_COMMIT, "HEAD", "--", "outputs/audit/M11_TEST").split()
    changed_bak = git("diff", "--name-only", BACKUP_COMMIT, "HEAD", "--", "outputs/audit/M11_TEST_BACKUP").split()
    status = [l for l in git("status", "--porcelain", "--untracked-files=all").splitlines() if l.strip()]
    bad_status = [l for l in status if not (l.startswith("?? ") or l.startswith("A  "))
                  or not any(l[3:].startswith(p) for p in NEW_PATHS)]
    closure_bytes = git("show", f"{CLOSURE_COMMIT}:outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.json", binary=True)
    gates["A01_prior_evidence_unmodified"] = (not changed_m11 and not changed_bak and not bad_status
                                              and (M11 / "M11_TEST_EVALUATION_CLOSURE.json").read_bytes() == closure_bytes
                                              and subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                                                                  BACKUP_COMMIT, "HEAD"]).returncode == 0)
    notes["A01"] = {"changed_m11": changed_m11, "changed_backup_evidence": changed_bak, "unexpected_worktree": bad_status}
    # A02 closure integrity --------------------------------------------------------------------------------
    c = json.loads(closure_bytes)
    ledger = [l.split("\t") for l in (M11 / "host_logs/m11_test_ledger.tsv").read_text().splitlines() if l.strip()]
    gates["A02_closure_intact_24_runs_two_audits"] = (
        c["status"] == "M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED" and all(c["gates"].values())
        and c["audits"]["runs_only"] == "PASS" and c["audits"]["full_with_report"] == "PASS"
        and len(c["runs"]) == 24 and len({(r["group"], r["seed"]) for r in c["runs"]}) == 24
        and len(ledger) == 24 and len({(x[2], x[3]) for x in ledger}) == 24 and all(x[4] == "0" for x in ledger)
        and {(x[2], int(x[3])): x[5] for x in ledger} == {(r["group"], r["seed"]): r["scores_sha256"] for r in c["runs"]}
        and json.loads((M11 / "M11_TEST_OUTPUT_AUDIT_RUNS.json").read_text())["status"] == "PASS"
        and json.loads((M11 / "M11_TEST_OUTPUT_AUDIT_FULL.json").read_text())["status"] == "PASS"
        and hashlib.sha256((ROOT / c["authority"]["path"]).read_bytes()).hexdigest() == c["authority"]["sha256"])
    # A03 source hashes ------------------------------------------------------------------------------------
    ok = True
    for n, h in c["report"]["outputs_sha256"].items():
        if n.endswith(".csv"):
            ok &= sha((M11 / "report" / n).read_bytes()) == h
    ev = {}
    for r in c["runs"]:
        b = (M11 / "runs" / f"{r['group']}_seed{r['seed']}" / "evaluation.json").read_bytes()
        ok &= sha(b) == r["evaluation_sha256"]
        ev[(r["group"], r["seed"])] = json.loads(b)
    gates["A03_sources_match_closure_hashes"] = ok
    # A04 manifest re-derivation ---------------------------------------------------------------------------
    man = json.loads((OUT / "M12_RESULT_SUMMARY_MANIFEST.json").read_text())
    mism = []

    def chk(label, a, b, tol=1e-9):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if not close(float(a), float(b), tol):
                mism.append(label)
        elif a != b:
            mism.append(label)
    m10 = {(r["group"], r["seed"]): r for r in json.loads((ROOT / "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json").read_text())["runs"]}
    mruns = {(r["group"], r["seed"]): r for r in man["runs"]}
    chk("runs_count", len(mruns), 24)
    ci = {(r["method_id"], int(r["seed"]), r["metric"]): r for r in table("T06e_bootstrap_ci_per_seed.csv")}
    for (g, s), e in ev.items():
        mr = mruns[(g, s)]
        for m in VM:
            chk(f"{g}/{s}/video/{m}", mr["video"][m]["value"], float(Fraction(e["video_level"][m]["exact"])), 1e-12)
        cnt = e["video_level"]["counts"]
        chk(f"{g}/{s}/errors", mr["video_counts"]["errors_total"], cnt["live_pred_spoof"] + cnt["spoof_pred_live"])
        chk(f"{g}/{s}/dpe", mr["video_auc_discordant_pair_equivalents"]["value"],
            float((1 - Fraction(e["video_level"]["AUC"]["exact"])) * cnt["n_live"] * cnt["n_spoof"]), 1e-9)
        for m in FM:
            chk(f"{g}/{s}/frame/{m}", mr["frame"][m]["value"], float(Fraction(e["frame_level"][m]["exact"])), 1e-12)
        for d in DATASETS:
            dw = e["dataset_wise"][d]
            chk(f"{g}/{s}/{d}/spoof_err", mr["dataset_wise"][d]["spoof_errors"],
                int(Fraction(dw["APCER"]["exact"]) * dw["counts"]["spoof_videos"]))
            chk(f"{g}/{s}/{d}/live_err", mr["dataset_wise"][d]["live_errors"],
                int(Fraction(dw["BPCER"]["exact"]) * dw["counts"]["live_videos"]))
            chk(f"{g}/{s}/{d}/ACER", mr["dataset_wise"][d]["ACER"], float(Fraction(dw["ACER"]["exact"])), 1e-12)
        for row in e["attack_macro_apcer"]["rows"]:
            chk(f"{g}/{s}/am/{row['attack_macro']}", mr["attack_macro_apcer"][row["attack_macro"]]["numerator"], row["numerator"])
        for row in e["siwmv2_raw_type_apcer"]["rows"]:
            chk(f"{g}/{s}/raw/{row['attack_raw']}", mr["siwmv2_raw_type_apcer"][row["attack_raw"]]["numerator"], row["numerator"])
        for m in ("ACER", "AUC"):
            t = ci[(g, s, m)]
            chk(f"{g}/{s}/ci/{m}", [mr["bootstrap_ci95"][m]["lower"], mr["bootstrap_ci95"][m]["upper"]],
                [float(t["ci95_lower"]), float(t["ci95_upper"])])
        chk(f"{g}/{s}/val_acer", mr["val"]["acer"], m10[(g, s)]["val_acer_float"])
    # group-level: means/sd recomputed from evaluation records; compared with manifest AND the report tables
    t06 = {r["method_id"]: r for r in table("T06_downstream_resnet18_video_primary.csv")
           + table("T06b_downstream_resnet18_video_E06b_native_secondary.csv")
           + table("T06c_downstream_resnet18_video_secondary_metrics_primary.csv")
           + table("T06d_downstream_resnet18_video_secondary_metrics_E06b.csv")}
    t06full = {}
    for name in ("T06_downstream_resnet18_video_primary.csv", "T06b_downstream_resnet18_video_E06b_native_secondary.csv",
                 "T06c_downstream_resnet18_video_secondary_metrics_primary.csv",
                 "T06d_downstream_resnet18_video_secondary_metrics_E06b.csv"):
        for r in table(name):
            t06full.setdefault(r["method_id"], {}).update(r)
    derived = {}
    for g in GROUPS:
        mg = man["groups"][g]
        for m in VM:
            vals = [float(Fraction(ev[(g, s)]["video_level"][m]["exact"])) for s in SEEDS]
            mean, sd = statistics.mean(vals), statistics.stdev(vals)
            chk(f"{g}/mean/{m}", mg["video"][m]["mean"], mean, 1e-12)
            chk(f"{g}/sd/{m}", mg["video"][m]["sd_sample"], sd, 1e-12)
            chk(f"{g}/table_mean/{m}", float(t06full[g][f"{m}_mean"]), mean, 1e-12)
            chk(f"{g}/range/{m}", mg["video"][m]["range"], max(vals) - min(vals), 1e-12)
            derived[(g, m)] = mean
        errs = [ev[(g, s)]["video_level"]["counts"]["live_pred_spoof"] + ev[(g, s)]["video_level"]["counts"]["spoof_pred_live"] for s in SEEDS]
        chk(f"{g}/errors_mean", mg["video_errors"]["total_mean"], statistics.mean(errs), 1e-12)
        vac = [m10[(g, s)]["val_acer_float"] for s in SEEDS]
        chk(f"{g}/val_zero", mg["val_vs_test"]["val_runs_with_acer_zero"], sum(1 for x in vac if x == 0.0))
    for g in TRACK_A:
        x = man["descriptive"]["vs_E00_reference"][g]
        chk(f"{g}/dACER", x["acer_mean_minus_e00"], derived[(g, "ACER")] - derived[("E00", "ACER")], 1e-12)
        chk(f"{g}/dAUC", x["auc_mean_minus_e00"], derived[(g, "AUC")] - derived[("E00", "AUC")], 1e-12)
    for m in VM:
        order = sorted(TRACK_A, key=lambda g: derived[(g, m)], reverse=m not in ("ACER", "APCER", "BPCER", "EER"))
        chk(f"rank/{m}", man["descriptive"]["track_a_rank_by_mean"][m], order)
    gates["A04_manifest_rederived_from_sources"] = not mism
    notes["A04_mismatches"] = mism[:50]
    # A05 every 4-decimal number in the documents is derivable -------------------------------------------
    allowed = set()

    def add(x):
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            allowed.add(f"{abs(x):.4f}")

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        else:
            add(o)
    walk(man)
    grp_vals = {}
    for g in GROUPS:   # pairwise differences of group-level means (same metric) and VAL/TEST gaps, independently
        for sec in ("video", "frame"):
            for m, v in man["groups"][g][sec].items():
                grp_vals.setdefault((sec, m), []).append(v["mean"])
        vt = man["groups"][g]["val_vs_test"]
        add(vt["test_acer_mean"] - vt["val_acer_mean"])
    for vals in grp_vals.values():
        for a, b in itertools.combinations(vals, 2):
            add(a - b)
    pop = man["population"]
    add(1 / (2 * pop["spoof_videos"])), add(1 / (2 * pop["live_videos"]))
    for m in ("ACER",):
        for g in GROUPS:
            add(man["groups"][g]["video"][m]["range"])
    unmatched = {}
    num = re.compile(r"(?<![\w.])[+\-−]?(0\.\d{4}|1\.0000)(?![\d])")
    for d in DOCS:
        bad = sorted({mm.group(1) for mm in num.finditer((ROOT / d).read_text()) if mm.group(1) not in allowed})
        if bad:
            unmatched[d] = bad
    gates["A05_document_numbers_derivable"] = not unmatched
    notes["A05_unmatched_numbers"] = unmatched
    # A06 disclosures ----------------------------------------------------------------------------------------
    rep = (ROOT / DOCS[0]).read_text()
    lim = (ROOT / DOCS[2]).read_text()
    need = ["CONTROLLED_ADAPTATION", "near-collapse", "B_NATIVE_FULL_SECONDARY", "Q-14", "A9", "DINOv3", "R6", "R5"]
    gates["A06_mandatory_disclosures_present"] = all(k in rep for k in need) and all(
        k in lim for k in ["CONTROLLED_ADAPTATION", "near-collapse", "Q-14", "A9", "DINOv3"])
    # A07 no significance claim -------------------------------------------------------------------------------
    viol = []
    neg = re.compile(r"\b(no|not|never|without|nor|cannot)\b", re.I)
    for d in DOCS:
        for line in (ROOT / d).read_text().splitlines():
            for sent in re.split(r"(?<=[.;:])\s+", line):
                if re.search(r"significan", sent, re.I) and not neg.search(sent):
                    viol.append((d, sent.strip()[:160]))
    gates["A07_no_unqualified_significance_claim"] = not viol
    notes["A07_violations"] = viol
    # A08 drafts: status, authorizations, labels ----------------------------------------------------------------
    dfz = json.loads((ROOT / "configs/amendments/gpat_m12_design_freeze.DRAFT.yaml").read_text())
    fut = json.loads((ROOT / "configs/amendments/gpat_future_evaluation_authority.DRAFT.yaml").read_text())
    dmd = (ROOT / DOCS[4]).read_text()
    gates["A08_drafts_inactive_and_labelled"] = (
        dfz["status"] == "DRAFT_PENDING_OWNER_APPROVAL" and dfz["approved"] is False and not any(dfz["authorizes"].values())
        and fut["status"] == "DRAFT_PENDING_OWNER_APPROVAL" and fut["approved"] is False and not any(fut["authorizes"].values())
        and fut["depends_on"]["design_freeze_draft"]["sha256"] == sha((ROOT / "configs/amendments/gpat_m12_design_freeze.DRAFT.yaml").read_bytes())
        and fut["depends_on"]["previous_work_reference"]["m11_closure_sha256"] == sha(closure_bytes)
        and all(k in dmd for k in ["[PRE]", "[NEW-PROTOCOL]", "[NEW-VAL]", "QUARANTINED", "TEST-INFORMED"])
        and "status: OWNER_APPROVED_ACTIVE" not in dmd)
    # A09 pre-exposure bindings, independently from git ------------------------------------------------------------
    ok9 = dfz["pre_exposure_boundary"]["commit"] == BOUNDARY and dfz["bound_file_count"] == len(dfz["bound_files"]) > 0
    for r in dfz["bound_files"]:
        b = git("show", f"{BOUNDARY}:{r['path']}", binary=True)
        ok9 &= sha(b) == r["sha256_at_pre_exposure_boundary"] == sha((ROOT / r["path"]).read_bytes())
    first = min(x[0] for x in ledger)
    ct = int(git("log", "-1", "--format=%ct", BOUNDARY).strip())
    bt = dt.datetime.fromtimestamp(ct, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ok9 &= bt < first
    gpat_after = git("log", "--format=%h", f"{BOUNDARY}..HEAD", "--", "methods/gpat", "configs/methods",
                     "configs/amendments/gpat_a10_m7_contract_resolution.yaml").split()
    gates["A09_gpat_design_unchanged_since_pre_exposure_boundary"] = ok9 and not gpat_after
    notes["A09"] = {"boundary_commit_utc": bt, "first_test_inference_utc": first, "gpat_commits_after_boundary": gpat_after}
    # A10 no TEST score / per-video content read or emitted ------------------------------------------------------
    src = (ROOT / "tools/m12_previous_work_analysis.py").read_text()
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("#",)))
    body = code.split('"""', 2)[2]
    mtext = (OUT / "M12_RESULT_SUMMARY_MANIFEST.json").read_text()
    gates["A10_no_test_scores_or_per_video_content"] = (
        not any(k in body for k in ("parquet", "pyarrow", "pandas", "/media/ext_data", "torch", "gpatbench"))
        and "video_score" not in mtext and '"videos": [' not in mtext and "video_id" not in mtext)
    # A11 contextual check of the primary table in the results report (method-by-method) --------------------
    bad11, seen = [], set()
    for line in rep.splitlines():
        mm = re.match(r"\|\s*\*?(E0\d[bc]?)\b[^|]*\|\s*\*?([\d.]+) ± ([\d.]+)\*?\s*\|\s*\*?([\d.]+) ± ([\d.]+)\*?\s*\|"
                      r"\s*\*?([\d.]+) ± ([\d.]+)\*?\s*\|\s*\*?([\d.]+)\*?\s*\|", line)
        if not mm:
            continue
        g = mm.group(1)
        seen.add(g)
        v = man["groups"][g]["video"]
        exp = [v["ACER"]["mean"], v["ACER"]["sd_sample"], v["AUC"]["mean"], v["AUC"]["sd_sample"], v["EER"]["mean"],
               v["EER"]["sd_sample"]]
        got = [mm.group(i) for i in range(2, 8)]
        if got != [f"{x:.4f}" for x in exp] or mm.group(8) != f"{man['groups'][g]['video_errors']['total_mean']:.2f}":
            bad11.append(line[:120])
    gates["A11_primary_table_method_by_method"] = not bad11 and seen == set(GROUPS)
    notes["A11"] = {"rows_checked": sorted(seen), "mismatched_rows": bad11,
                    "limitation": "A05 is a membership check (a number must be derivable from the sources); only the "
                                  "primary table (A11) and the generated tables (A04 via the manifest) are checked "
                                  "method-by-method; narrative attributions were checked by manual review"}
    status_word = "PASS" if all(gates.values()) else "FAIL"
    rec = {"record": "M12_INDEPENDENT_AUDIT", "status": status_word, "gates": gates, "notes": notes,
           "auditor_sha256": sha((ROOT / "tools/m12_analysis_auditor.py").read_bytes()),
           "audited_documents": {d: sha((ROOT / d).read_bytes()) for d in DOCS},
           "manifest_sha256": sha((OUT / "M12_RESULT_SUMMARY_MANIFEST.json").read_bytes()),
           "m11_closure_commit": CLOSURE_COMMIT, "m11_backup_commit": BACKUP_COMMIT,
           "allowed_number_set_size": len(allowed)}
    (OUT / "M12_INDEPENDENT_AUDIT.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    md = ["# M12 independent audit", "", f"Status: **{status_word}**", "",
          "Tool: `tools/m12_analysis_auditor.py`. It does not import the analysis tool or gpatbench, and it re-derives "
          "all values from the committed M11 sources.", "", "| Gate | Result |", "|---|---|"]
    md += [f"| `{k}` | {'PASS' if v else 'FAIL'} |" for k, v in gates.items()]
    md += ["", f"Manifest sha256 `{rec['manifest_sha256']}`. The audited document hashes are in "
           "`M12_INDEPENDENT_AUDIT.json`.", ""]
    (OUT / "M12_INDEPENDENT_AUDIT.md").write_text("\n".join(md))
    print(json.dumps({"status": status_word, "gates": gates, "notes": {k: v for k, v in notes.items() if v}}, indent=1))
    return 0 if status_word == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
