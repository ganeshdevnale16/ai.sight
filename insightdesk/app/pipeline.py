"""Orchestration: analyse a dataset, generate reports, learn templates."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd

from . import analytics, cleaning, enrich, ingest, insights, reporting, storage, taxonomy, template_extract
from .config import DATASET_DIR
from .llm import get_provider


def ds_dir(did) -> Path:
    p = DATASET_DIR / did
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_path(did) -> Path:
    d = ds_dir(did)
    files = [f for f in d.iterdir() if f.stem == "raw"]  # the upload is saved as raw.<ext>
    if not files:
        raise FileNotFoundError("The original upload is missing. Upload the file again.")
    return files[0]


_cache: dict = {}


def load_frame(did) -> pd.DataFrame:
    p = ds_dir(did) / "clean.pkl"
    mt = p.stat().st_mtime
    hit = _cache.get(did)
    if hit and hit[0] == mt:
        return hit[1]
    with open(p, "rb") as f:
        df = pickle.load(f)
    _cache[did] = (mt, df)
    return df


def load_facts(did) -> dict:
    return json.loads((ds_dir(did) / "facts.json").read_text())


def lens_config():
    s = storage.get_settings()
    lenses = s.get("lens_taxonomy")
    return lenses if isinstance(lenses, list) and lenses else None


COMBINE_KEYS = ("brand_terms", "exclude_terms", "owned_handles", "frame_terms")


def is_combined(ds) -> bool:
    return bool((ds or {}).get("config", {}).get("combine_of"))


def combined_sources(ds) -> list:
    """Datasets that feed a combined dataset: 'all' = every analysed, non-combined dataset."""
    want = ds["config"].get("combine_of")
    pool = [d for d in storage.list_datasets() if not is_combined(d) and d["status"] == "ready"
            and (DATASET_DIR / d["id"] / "clean.pkl").exists()]
    if want == "all":
        return sorted(pool, key=lambda d: d["created_at"])
    ids = list(want or [])
    by = {d["id"]: d for d in pool}
    return [by[i] for i in ids if i in by]


def sources_signature(sources) -> str:
    return "|".join(f"{d['id']}:{int((DATASET_DIR / d['id'] / 'clean.pkl').stat().st_mtime)}" for d in sources)


def is_stale(ds) -> bool:
    if not is_combined(ds) or ds["status"] != "ready":
        return False
    try:
        return ds["meta"].get("signature") != sources_signature(combined_sources(ds))
    except FileNotFoundError:
        return True


def load_raw(did) -> pd.DataFrame | None:
    """The original uploaded columns, row-aligned with load_frame(did). None for datasets analysed before this existed."""
    p = ds_dir(did) / "original.pkl"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    hit = _cache.get(("raw", did))
    if hit and hit[0] == mt:
        return hit[1]
    with open(p, "rb") as f:
        raw = pickle.load(f)
    _cache[("raw", did)] = (mt, raw)
    return raw


def _assert_all_rows(df, expected, log):
    if len(df) != expected:
        raise RuntimeError(f"Row check failed: {expected:,} rows were read but {len(df):,} reached the analysis. "
                           "Nothing was saved.")
    excluded = int((~df["actionable"]).sum())
    log(f"Row check: all {expected:,} rows kept (none deleted); {excluded:,} are flagged in the excluded bin "
        "and stay searchable")


def _build_single(did, ds, cfg, log):
    log("Reading file")
    notes: list = []
    raw = ingest.read_table(raw_path(did), notes)
    if raw.empty:
        raise ValueError("The file has no rows.")
    log(f"Read {len(raw):,} rows × {raw.shape[1]} columns")
    for n in notes:
        log(n)
    auto = ingest.auto_map(raw)
    mapping = {**auto}
    for k, col in (cfg.get("mapping_overrides") or {}).items():
        if k in mapping:
            mapping[k] = {"column": col or None, "method": "manual" if col else None}
    df = ingest.build_canonical(raw, mapping)
    if df["text"].str.len().fillna(0).sum() == 0:
        raise ValueError("No text column was found. Pick the text column under Column mapping and re-run.")
    df["dataset"] = ds["name"]
    df["dataset_id"] = did
    log("Mapped columns; tagging lenses, emotions and flags")
    df = taxonomy.tag(df, lens_config())
    meta_extra = {"rows": len(raw), "columns": list(map(str, raw.columns)), "mapping": mapping,
                  "column_profile": ingest.column_profile(raw), "field_help": ingest.FIELD_HELP, "notes": notes}
    return df, raw.reset_index(drop=True), cfg, meta_extra


def _build_combined(did, ds, cfg, log):
    sources = combined_sources(ds)
    if not sources:
        raise ValueError("There are no analysed datasets to combine yet. Upload at least one file first.")
    log(f"Combining {len(sources)} dataset(s): " + ", ".join(d["name"] for d in sources))
    frames, raws = [], []
    for d in sources:
        f = load_frame(d["id"]).copy()
        f["dataset"] = d["name"]
        f["dataset_id"] = d["id"]
        r = load_raw(d["id"])
        if r is None or len(r) != len(f):
            r = pd.DataFrame(index=range(len(f)))
        frames.append(f.reset_index(drop=True))
        raws.append(r.reset_index(drop=True))
        log(f"  {d['name']}: {len(f):,} rows")
    df = pd.concat(frames, ignore_index=True, sort=False)
    raw = pd.concat(raws, ignore_index=True, sort=False)
    df["row_id"] = range(len(df))
    if "source_row" not in df:
        df["source_row"] = pd.NA
    for col, default in (("lenses", None), ("flags", None)):
        if col in df:
            df[col] = df[col].map(lambda L: list(L) if isinstance(L, (list, tuple)) else [])
    for c in ("emergent_topic",):
        if c in df:
            df[c] = df[c].fillna("")
    # brand terms etc.: the combined dataset's own settings win, else the union of its sources'
    eff = dict(cfg)
    for k in COMBINE_KEYS:
        if not eff.get(k):
            eff[k] = sorted({t for d in sources for t in (d["config"].get(k) or [])})
    if not eff.get("primary_entity"):
        prim = [d["meta"].get("primary_entity") for d in sources if d["config"].get("primary_entity")]
        if prim:
            eff["primary_entity"] = prim[0]
    meta_extra = {"rows": len(df), "columns": list(map(str, raw.columns)), "mapping": {},
                  "column_profile": ingest.column_profile(raw), "field_help": ingest.FIELD_HELP,
                  "kind": "combined", "signature": sources_signature(sources),
                  "sources": [{"id": d["id"], "name": d["name"], "rows": d["meta"].get("rows")} for d in sources],
                  "notes": [f"Combined from {len(sources)} datasets; every row of each is included."]}
    return df, raw, eff, meta_extra


def _mapped_columns(meta_extra, did) -> set:
    """Original columns already used for the standard fields (not 'extra' columns)."""
    maps = [meta_extra.get("mapping") or {}]
    for src in meta_extra.get("sources") or []:
        d = storage.get_dataset(src["id"])
        if d:
            maps.append(d["meta"].get("mapping") or {})
    return {v.get("column") for m in maps for v in m.values() if isinstance(v, dict) and v.get("column")}


def analyse(did, log):
    ds = storage.get_dataset(did)
    cfg = ds["config"]
    storage.update_dataset(did, status="analysing")
    try:
        combined = is_combined(ds)
        build = _build_combined if combined else _build_single
        df, raw, cfg_run, meta_extra = build(did, ds, cfg, log)
        expected = len(df)
        lenses = lens_config()
        log("Running the relevance & noise gate (rows are flagged, never deleted)")
        df = cleaning.apply_noise_gate(df, cfg_run)
        if cfg.get("ai_enrich"):
            df = enrich.ai_enrich(df, cfg.get("provider"), int(cfg.get("ai_sample", 400)), lenses, log)
        _assert_all_rows(df, expected, log)
        gate = cleaning.gate_summary(df, float(cfg_run.get("theta", 0.5)))
        log(f"Kept {gate['actionable_items']:,} actionable of {gate['total_ingested']:,} ({gate['signal_rate_pct']}%)")
        cfg_eff = {**cfg_run, "lenses": lenses}
        facts = analytics.build_facts(df, cfg_eff, gate)
        df["author_type"] = analytics.author_types(df, analytics.owned_tokens_for(df, cfg_run) or
                                                   [str(facts["meta"]["primary_entity"]).lower().replace(" ", "")])
        log("Finding insights in the data")
        facts["insights"] = insights.build(df, facts, raw, skip_columns=_mapped_columns(meta_extra, did))
        facts["meta"]["datasets"] = [{"dataset": k, "rows": int(v)} for k, v in df["dataset"].value_counts().items()]
        facts["meta"]["combined"] = combined
        drop = [c for c in ("norm_text",) if c in df]
        with open(ds_dir(did) / "clean.pkl", "wb") as f:
            pickle.dump(df.drop(columns=drop), f)
        with open(ds_dir(did) / "original.pkl", "wb") as f:
            pickle.dump(raw, f)
        (ds_dir(did) / "facts.json").write_text(json.dumps(facts, default=str))
        meta = {**meta_extra, "data_health": gate, "overview": facts["overview"],
                "primary_entity": facts["meta"]["primary_entity"], "entities": facts["meta"]["entities"],
                "period": [facts["meta"]["period_start"], facts["meta"]["period_end"]],
                "insight_count": len(facts["insights"])}
        storage.update_dataset(did, status="ready", meta=meta)
        log(f"Analysis complete · {len(facts['insights'])} insights found")
        return {"dataset_id": did}
    except Exception:
        storage.update_dataset(did, status="error")
        raise


def combined_dataset(create: bool = False):
    """The one 'All datasets — combined' dataset (created on demand)."""
    for d in storage.list_datasets():
        if d["config"].get("combine_of") == "all":
            return d
    if not create:
        return None
    did = storage.create_dataset("All datasets — combined", "(combined)", {"combine_of": "all", "theta": 0.5})
    return storage.get_dataset(did)


def refresh_combined(log, only_if_stale=True):
    """Rebuild every combined dataset whose sources changed."""
    for d in storage.list_datasets():
        if not is_combined(d):
            continue
        if only_if_stale and d["status"] == "ready" and not is_stale(d):
            continue
        if not combined_sources(d):
            continue
        log(f"Refreshing '{d['name']}' with the latest data")
        analyse(d["id"], log)


def analyse_then_combine(did, log):
    out = analyse(did, log)
    try:
        refresh_combined(log)
    except Exception as e:  # the upload itself succeeded; a combine problem must not hide that
        log(f"Combined dataset not refreshed: {e}")
    return out


def explain_insights(did, provider_name, question=""):
    facts = load_facts(did)
    provider = get_provider(provider_name)
    text = insights.explain(provider, facts, question)
    return {"text": text, "provider": provider.name}


def generate_report(did, provider_name, template_id, focus, log):
    df = load_frame(did)
    facts = load_facts(did)
    provider = get_provider(provider_name)
    # One report format only: the built-in layout (sample-report layouts are no longer used for reports).
    bp, kind = reporting.standard_blueprint(facts), "standard"
    log(f"Computing {len(bp['sections'])} sections from the data")
    sections = reporting.resolve(bp, df, facts)
    log("Writing the narrative")
    ai = reporting.write_narrative(provider, bp.get("name", "Report"), sections, facts, focus)
    quality = reporting.verify_numbers(ai, facts, sections)
    log(f"Numbers check: {quality['verified']} of {quality['checked']} figures traced to the data")
    org = storage.get_settings().get("org_name") or "Reputation Intelligence"
    spec = reporting.build_spec(bp, sections, ai, facts, org, kind)
    spec["method_text"] = reporting.method_text(facts, quality)
    html = reporting.render_html(spec)
    unavailable = [k["source_label"] or k["label"] for s in sections for k in s["kpis"] if not k["available"]]
    quality["unavailable_kpis"] = unavailable
    rid = storage.save_report(did, spec["title"], kind, None, provider.name,
                              {"blueprint": bp, "ai": ai}, html, quality)
    log("Report ready")
    return {"report_id": rid}


def learn_template(path: Path, name, did, provider_name, log):
    provider = get_provider(provider_name)
    log("Reading the sample report")
    extracted = template_extract.extract(path, log)
    df, facts = load_frame(did), load_facts(did)
    log("Studying its structure and KPIs, and mapping them to your data")
    bp = reporting.build_template_blueprint(provider, extracted, facts, df)
    tid = storage.save_template(name or bp.get("name") or path.stem, path.name, bp)
    n_un = sum(1 for s in bp["sections"] for k in s.get("kpis", []) if k.get("available") is False)
    log(f"Template saved: {len(bp['sections'])} sections, {n_un} KPI(s) not available in this data")
    return {"template_id": tid}
