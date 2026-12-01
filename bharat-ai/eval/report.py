"""Report generator: language status table (Verified / Beta / Experimental).

Usage:  python eval/report.py <run_dir> [--ratings rater1.csv rater2.csv ...]

Status rules come from the plan (section 6 of the build plan):
  Verified     = every applicable requirement met
  Beta         = about half or more met
  Experimental = below that
A requirement that has not been measured yet counts as NOT met. Native-script LID
is measured in Part 3, so no language can be Verified before then. That is intended.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

SHARED = {"Hindi", "Marathi", "Bengali", "Assamese"}
ROMANIZED = {"Thanglish", "Hinglish"}
BASELINE = {"English"}
T_RESP, T_SHARED, T_FLUENCY, MIN_RATERS = 0.90, 0.95, 3.5, 2


def load_results(run_dir: Path) -> list[dict]:
    rows = []
    with (run_dir / "results.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_ratings(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        with Path(p).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    flu = float(str(r.get("fluency_1to5", "")).strip())
                except ValueError:
                    flu = None
                if flu is not None and not (1 <= flu <= 5):
                    flu = None
                yn = str(r.get("correct_language_yn", "")).strip().lower()[:1]
                out.append({
                    "prompt_id": r.get("prompt_id"), "run": str(r.get("run", "1")),
                    "rater": (r.get("rater") or "").strip() or Path(p).stem,
                    "fluency": flu, "lang_yn": yn if yn in ("y", "n") else None,
                })
    return out


def pct(vals: list[bool]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def fmt_pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def med(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 2) if vals else None


def summarize(rows: list[dict], ratings: list[dict]) -> list[dict]:
    langs = list(dict.fromkeys(r["lang"] for r in rows))
    id_lang = {r["id"]: r["lang"] for r in rows}
    out = []
    for lang in langs:
        rs = [r for r in rows if r["lang"] == lang and not r.get("error")]
        errs = sum(1 for r in rows if r["lang"] == lang and r.get("error"))
        s = {"lang": lang, "n": len(rs), "errors": errs}
        s["script"] = pct([r["script_ok"] for r in rs])
        s["shared"] = pct([r["disamb_ok"] for r in rs if r["disamb_ok"] is not None]) if lang in SHARED else None
        s["resp"] = pct([r["lang_ok"] for r in rs if r["lang_ok"] is not None])
        s["ttft"] = med([r.get("ttft_s") for r in rs])
        s["tok_s"] = med([r.get("gen_tok_s") for r in rs])
        s["tok_char"] = med([r.get("tokens_per_char") for r in rs])
        s["truncated"] = sum(1 for r in rs if r.get("truncated"))
        lr = [x for x in ratings if id_lang.get(x["prompt_id"]) == lang and x["fluency"] is not None]
        s["fluency"] = round(statistics.mean(x["fluency"] for x in lr), 2) if lr else None
        s["raters"] = len({x["rater"] for x in lr})
        s["status"], s["met"], s["applicable"], s["note"] = status_for(s)
        out.append(s)
    return out


def status_for(s: dict):
    lang = s["lang"]
    if lang in BASELINE:
        return "Baseline", 0, 0, "English is the comparison baseline, not a supported-language claim."
    met, app, notes = 0, 0, []
    # 1) native-script LID: Part 3
    app += 1
    notes.append("LID not measured (Part 3)")
    # 2) correct response language
    app += 1
    if lang in ROMANIZED:
        notes.append("response-language check arrives in Part 3")
    else:
        resp = s["script"] if lang in SHARED else s["resp"]  # shared langs: script here, language below
        if resp is not None and resp >= T_RESP:
            met += 1
        else:
            notes.append(f"response script {fmt_pct(resp)} (< {T_RESP:.0%})")
    # 3) shared-script disambiguation
    if lang in SHARED:
        app += 1
        if s["shared"] is not None and s["shared"] >= T_SHARED:
            met += 1
        else:
            notes.append(f"shared-script {fmt_pct(s['shared'])} (< {T_SHARED:.0%})")
    # 4) human fluency
    app += 1
    if s["fluency"] is not None and s["fluency"] >= T_FLUENCY and s["raters"] >= MIN_RATERS:
        met += 1
    elif s["fluency"] is None:
        notes.append("no human ratings yet")
    elif s["raters"] < MIN_RATERS:
        notes.append(f"only {s['raters']} rater(s), need {MIN_RATERS}")
    else:
        notes.append(f"fluency {s['fluency']} (< {T_FLUENCY})")
    if s["n"] < 10:
        notes.append(f"small sample (n={s['n']}): use --runs 3")
    if s["errors"]:
        notes.append(f"{s['errors']} request error(s)")
    status = "Verified" if met == app else ("Beta" if met / app >= 0.5 else "Experimental")
    return status, met, app, "; ".join(notes)


def agreement(rows: list[dict], ratings: list[dict]) -> str | None:
    auto = {(r["id"], str(r["run"])): r["lang_ok"] for r in rows if r["lang_ok"] is not None}
    pairs = [(auto[(x["prompt_id"], x["run"])], x["lang_yn"] == "y")
             for x in ratings if x["lang_yn"] and (x["prompt_id"], x["run"]) in auto]
    if not pairs:
        return None
    ok = sum(a == h for a, h in pairs)
    return f"Auto language check agrees with human yes/no on {ok}/{len(pairs)} rated replies ({ok / len(pairs):.0%})."


def write_report(run_dir: Path, rating_paths: list[Path] | None = None) -> Path:
    run_dir = Path(run_dir)
    rows = load_results(run_dir)
    ratings = load_ratings(rating_paths or [])
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8")) if (run_dir / "run_meta.json").exists() else {}
    summ = summarize(rows, ratings)

    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["language", "status", "n", "script_ok", "shared_script_ok", "response_language_ok",
                    "fluency", "raters", "ttft_s", "gen_tok_s", "tokens_per_char", "truncated", "note"])
        for s in summ:
            w.writerow([s["lang"], s["status"], s["n"], fmt_pct(s["script"]), fmt_pct(s["shared"]), fmt_pct(s["resp"]),
                        s["fluency"] or "", s["raters"], s["ttft"], s["tok_s"], s["tok_char"], s["truncated"], s["note"]])

    cols = ["prompt_id", "lang", "run", "prompt", "response", "rater", "fluency_1to5", "correct_language_yn", "notes"]
    with (run_dir / "ratings_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["id"], r["lang"], r["run"], r["prompt"], r["response"], "", "", "", ""])

    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        keys = ["id", "lang", "category", "run", "ttft_s", "gen_tok_s", "out_tokens", "tokens_per_char", "done_reason",
                "truncated", "script_ok", "disamb_ok", "lang_ok", "native_ratio", "wrong_script_ratio", "note",
                "error", "prompt", "response"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    L = []
    L.append("# Bharat AI - Evaluation report\n")
    L.append(f"- Model: **{meta.get('model', '?')}**   |   Run: `{run_dir.name}`   |   Date: {meta.get('date', '?')}")
    L.append(f"- Prompts: {len(rows)} replies ({meta.get('prompts_file', '?')}), runs per prompt: {meta.get('runs', '?')}")
    L.append(f"- Machine: {meta.get('machine', '?')}")
    L.append(f"- System prompt: {'on' if meta.get('use_system_prompt', True) else 'OFF'}   |   num_predict {meta.get('num_predict', '?')}, "
             f"num_ctx {meta.get('num_ctx', '?')}, temperature {meta.get('temperature', '?')}")
    if meta.get("partial"):
        L.append("- **Partial run** (stopped early). Re-run with `--resume` to finish.")
    L.append("\n## Language status (provisional)\n")
    L.append("| Language | Status | Script OK | Shared-script | Fluency (raters) | TTFT s | tok/s | Notes |")
    L.append("|---|---|---|---|---|---|---|---|")
    for s in summ:
        flu = f"{s['fluency']} ({s['raters']})" if s["fluency"] is not None else "-"
        L.append(f"| {s['lang']} | **{s['status']}** ({s['met']}/{s['applicable']}) | {fmt_pct(s['script'])} | "
                 f"{fmt_pct(s['shared'])} | {flu} | {s['ttft']} | {s['tok_s']} | {s['note']} |")
    ag = agreement(rows, ratings)
    L.append("\n" + (ag or "No human yes/no ratings loaded yet."))
    L.append("\n**How to read this.** Requirements met / applicable are counted per the plan thresholds. Unmeasured "
             "requirements count as not met, so nothing can be Verified until Part 3 (native-script LID) and human "
             "ratings from at least 2 native raters exist. Automatic checks use script ranges and marker words; they "
             "catch wrong-script and wrong-language replies but cannot judge fluency or correctness.\n")

    bad = [r for r in rows if not r.get("error") and (not r["script_ok"] or r["lang_ok"] is False)]
    L.append(f"## Replies that failed the automatic check ({len(bad)})\n")
    for r in bad[:40]:
        snippet = r["response"].replace("\n", " ")[:90]
        L.append(f"- `{r['id']}` run {r['run']}: {r['note']} - \"{snippet}\"")
    if len(bad) > 40:
        L.append(f"- ... and {len(bad) - 40} more in results.csv")
    errs = [r for r in rows if r.get("error")]
    if errs:
        L.append(f"\n## Request errors ({len(errs)})\n")
        for r in errs[:10]:
            L.append(f"- `{r['id']}`: {r['error']}")
    L.append("\n## Files\n- `results.csv` all replies and checks\n- `summary.csv` the table above\n"
             "- `ratings_template.csv` give one copy to each native rater (fill rater, fluency_1to5, correct_language_yn)\n"
             "\nAfter ratings: `python eval/report.py " + str(run_dir) + " --ratings rater1.csv rater2.csv`\n")
    path = run_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def print_table(run_dir: Path, rating_paths=None):
    summ = summarize(load_results(Path(run_dir)), load_ratings(rating_paths or []))
    print(f"\n{'Language':<10} {'Status':<13} {'Script':>6} {'Shared':>6} {'Fluency':>8} {'TTFT':>6} {'tok/s':>6}")
    for s in summ:
        flu = "-" if s["fluency"] is None else f"{s['fluency']}"
        print(f"{s['lang']:<10} {s['status']:<13} {fmt_pct(s['script']):>6} {fmt_pct(s['shared']):>6} "
              f"{flu:>8} {str(s['ttft']):>6} {str(s['tok_s']):>6}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ratings", nargs="*", default=[])
    a = ap.parse_args()
    p = write_report(Path(a.run_dir), [Path(x) for x in a.ratings])
    print_table(Path(a.run_dir), [Path(x) for x in a.ratings])
    print(f"\nReport written: {p}")
