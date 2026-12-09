"""HTTP API + static front end."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import chat, pipeline, query_engine, storage
from .config import (ADMIN_TOKEN, APP_PASSWORD, EPHEMERAL_STORAGE, SESSION_HOURS, BASE_DIR, DEFAULT_AZURE_API_VERSION, DEFAULT_AZURE_DEPLOYMENT,
                     DEFAULT_AZURE_ENDPOINT, DEFAULT_CLAUDE_MODEL, DEFAULT_FOUNDRY_API_VERSION, MAX_UPLOAD_MB, UPLOAD_DIR)
from .llm import (PRESETS, LLMError, connections, custom_models, default_provider, foundry_base_url, get_provider,
                  is_known, provider_status, test_connection)
from .security import check_password, make_session, valid_session
from .taxonomy import DEFAULT_LENSES

log = logging.getLogger("insightdesk")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="InsightDesk", docs_url="/api/docs", redoc_url=None)
storage.init()

DATA_EXT = {".csv", ".xlsx", ".xlsm", ".xls", ".json", ".txt", ".md", ".tsv"}
SAMPLE_EXT = {".pdf", ".pptx", ".potx", ".docx", ".dotx", ".xlsx", ".xls", ".csv", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".txt", ".md"}


# ------------------------------------------------------------------ auth
COOKIE = "insightdesk_session"
_fails: dict = {}


def require_access(request: Request, x_access_token: str | None = Header(default=None)):
    """Signed session cookie (browser) or X-Access-Token header = password (scripts)."""
    if not APP_PASSWORD:
        return
    if x_access_token and check_password(x_access_token, APP_PASSWORD):
        return
    if valid_session(request.cookies.get(COOKIE)):
        return
    raise HTTPException(401, "Please sign in")


@app.get("/api/session")
def session_state(request: Request):
    return {"auth_required": bool(APP_PASSWORD), "ephemeral": EPHEMERAL_STORAGE, "max_upload_mb": MAX_UPLOAD_MB,
            "signed_in": (not APP_PASSWORD) or valid_session(request.cookies.get(COOKIE))}


@app.post("/api/login")
async def login(request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    now = time.time()
    recent = [t for t in _fails.get(ip, []) if now - t < 300]
    if len(recent) >= 5:
        raise HTTPException(429, "Too many wrong attempts. Wait 5 minutes and try again.")
    body = await request.json()
    if not APP_PASSWORD:
        return {"ok": True}
    if not check_password(body.get("password", ""), APP_PASSWORD):
        recent.append(now)
        _fails[ip] = recent
        time.sleep(1)
        raise HTTPException(401, "Wrong password")
    _fails.pop(ip, None)
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    resp = JSONResponse({"ok": True})
    resp.set_cookie(COOKIE, make_session(SESSION_HOURS), max_age=SESSION_HOURS * 3600, httponly=True,
                    samesite="lax", secure=secure, path="/")
    return resp


@app.post("/api/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


def require_admin(x_admin_token: str | None = Header(default=None), _=Depends(require_access)):
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(403, "Admin token required to change settings")


@app.exception_handler(LLMError)
async def llm_error(_: Request, exc: LLMError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


# ------------------------------------------------------------------ jobs
JOBS: dict = {}
_jlock = threading.Lock()


def start_job(kind, fn, *args, **kw):
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "kind": kind, "status": "running", "progress": [], "result": None, "error": None,
           "started": time.time()}
    with _jlock:
        JOBS[jid] = job

    def logf(msg):
        job["progress"].append({"t": round(time.time() - job["started"], 1), "msg": msg})

    def run():
        try:
            job["result"] = fn(*args, log=logf, **kw)
            job["status"] = "done"
        except Exception as e:  # noqa
            log.error("job %s failed: %s", jid, traceback.format_exc())
            job["status"], job["error"] = "error", str(e) or e.__class__.__name__
        job["finished"] = time.time()

    threading.Thread(target=run, daemon=True).start()
    return jid


@app.get("/api/jobs/{jid}", dependencies=[Depends(require_access)])
def get_job(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "Job not found (the server may have restarted)")
    return j


def _save_upload(file: UploadFile, dest: Path, allowed: set):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed))}")
    size, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with open(dest, "wb") as out:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB")
            out.write(chunk)
    return ext


# ------------------------------------------------------------------ settings
@app.get("/api/settings", dependencies=[Depends(require_access)])
def get_settings():
    s = storage.get_settings(include_secrets=False)
    st = provider_status()
    return {
        "default_provider": default_provider(),
        "providers": {
            "claude": {"configured": st["claude"], "key_masked": s.get("anthropic_api_key", ""),
                       "key_from_env": st["claude"] and not s.get("anthropic_api_key"),
                       "model": s.get("anthropic_model") or DEFAULT_CLAUDE_MODEL},
            "azure_openai": {"configured": st["azure_openai"], "key_masked": s.get("azure_openai_api_key", ""),
                             "key_from_env": st["azure_openai"] and not s.get("azure_openai_api_key"),
                             "endpoint": s.get("azure_openai_endpoint") or DEFAULT_AZURE_ENDPOINT,
                             "deployment": s.get("azure_openai_deployment") or DEFAULT_AZURE_DEPLOYMENT,
                             "api_version": s.get("azure_openai_api_version") or DEFAULT_AZURE_API_VERSION},
        },
        "foundry": {"configured": st.get("foundry", False), "key_masked": s.get("foundry_api_key", ""),
                    "key_from_env": st.get("foundry", False) and not s.get("foundry_api_key"),
                    "endpoint": s.get("foundry_endpoint") or os.getenv("FOUNDRY_ENDPOINT", ""),
                    "deployment": s.get("foundry_deployment") or os.getenv("FOUNDRY_DEPLOYMENT", ""),
                    "api_style": s.get("foundry_api_style") or "auto",
                    "api_version": s.get("foundry_api_version") or DEFAULT_FOUNDRY_API_VERSION},
        "custom_models": [{**{k: m.get(k) for k in ("id", "name", "base_url", "model", "from_env")},
                           "key_masked": s.get(f"custom_key_{m['id']}", ""),
                           "configured": st.get("custom:" + m["id"], False)} for m in custom_models(s)],
        "connections": connections(),
        "presets": PRESETS,
        "org_name": s.get("org_name") or "",
        "lens_taxonomy": s.get("lens_taxonomy") or DEFAULT_LENSES,
        "admin_required": bool(ADMIN_TOKEN),
    }


@app.post("/api/settings", dependencies=[Depends(require_admin)])
async def save_settings(request: Request):
    body = await request.json()
    if "custom_models" in body and isinstance(body["custom_models"], list):
        _save_custom_models(body["custom_models"])  # validates first, so a bad entry saves nothing else
    plain = {"default_provider", "anthropic_model", "azure_openai_endpoint", "azure_openai_deployment",
             "azure_openai_api_version", "org_name", "foundry_endpoint", "foundry_deployment", "foundry_api_style",
             "foundry_api_version"}
    for k in plain:
        if k in body and body[k] is not None:
            storage.set_setting(k, str(body[k]).strip())
    for k in ("anthropic_api_key", "azure_openai_api_key", "foundry_api_key"):
        v = body.get(k)
        if v:  # empty means "keep existing"
            storage.set_setting(k, v.strip())
        if body.get(f"clear_{k}"):
            storage.delete_setting(k)
    if "lens_taxonomy" in body:
        lt = body["lens_taxonomy"]
        if lt in (None, "", []):
            storage.delete_setting("lens_taxonomy")
        else:
            if not isinstance(lt, list) or not all(isinstance(x, dict) and x.get("name") and isinstance(x.get("terms"), list) for x in lt):
                raise HTTPException(400, "Lens taxonomy must be a list of {name, terms[], action}")
            storage.set_setting("lens_taxonomy", lt)
    return get_settings()


def _slug(text):
    return (re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:24] or "model") + "-" + uuid.uuid4().hex[:4]


def _save_custom_models(items):
    """Replace the list of third-party models. Keys are stored encrypted; an empty key keeps the saved one."""
    s = storage.get_settings()
    old = {m.get("id") for m in (s.get("custom_models") or []) if isinstance(m, dict)}
    clean = []
    for it in items:
        if not isinstance(it, dict) or it.get("from_env"):
            continue
        name, base, model = str(it.get("name") or "").strip(), str(it.get("base_url") or "").strip(), str(it.get("model") or "").strip()
        if not (name and base and model):
            raise HTTPException(400, "Each third-party model needs a name, a base URL and a model name")
        if not re.match(r"^https?://", base):
            raise HTTPException(400, f"Base URL for '{name}' must start with https:// (or http:// for a local server)")
        cid = it.get("id") if it.get("id") in old else _slug(name)
        clean.append({"id": cid, "name": name, "base_url": base, "model": model})
        if it.get("api_key"):
            storage.set_setting(f"custom_key_{cid}", str(it["api_key"]).strip())
        if it.get("clear_key"):
            storage.delete_setting(f"custom_key_{cid}")
    for gone in old - {m["id"] for m in clean}:
        storage.delete_setting(f"custom_key_{gone}")
    storage.set_setting("custom_models", clean)


@app.post("/api/settings/test", dependencies=[Depends(require_admin)])
async def test_provider(request: Request):
    """Test a saved connection, or an unsaved one from the form (`draft`)."""
    body = await request.json()
    import anyio
    name, draft = body.get("provider"), body.get("draft") or None
    info = await anyio.to_thread.run_sync(lambda: test_connection(name, draft))
    # Foundry on "Automatic": remember the route that answered, so reports and chat use it too
    if name == "foundry" and info.get("api_style"):
        s = storage.get_settings()
        same_ep = not (draft or {}).get("endpoint") or (draft or {}).get("endpoint", "").strip() == (s.get("foundry_endpoint") or "")
        if same_ep and (s.get("foundry_api_style") or "auto") == "auto":
            storage.set_setting("foundry_api_style", info["api_style"])
            info["saved_style"] = True
    return info


@app.post("/api/settings/foundry-url", dependencies=[Depends(require_access)])
async def foundry_url(request: Request):
    """Show which URL an endpoint resolves to, so users can check before testing."""
    body = await request.json()
    base, style = foundry_base_url(body.get("endpoint", ""), body.get("api_style") or "auto")
    return {"base_url": base, "style": style}


# ------------------------------------------------------------------ datasets
@app.get("/api/datasets", dependencies=[Depends(require_access)])
def list_datasets():
    out = []
    for d in storage.list_datasets():
        comb = pipeline.is_combined(d)
        out.append({"id": d["id"], "name": d["name"], "filename": d["filename"], "created_at": d["created_at"],
                    "status": d["status"], "rows": d["meta"].get("rows"), "period": d["meta"].get("period"),
                    "primary_entity": d["meta"].get("primary_entity"), "kind": "combined" if comb else "file",
                    "sources": d["meta"].get("sources") if comb else None,
                    "stale": pipeline.is_stale(d) if comb else False,
                    "insight_count": d["meta"].get("insight_count")})
    # combined first, then newest uploads
    return sorted(out, key=lambda x: (x["kind"] != "combined", -x["created_at"]))


@app.post("/api/combined", dependencies=[Depends(require_access)])
def build_combined():
    """Create (or refresh) the 'All datasets — combined' dataset from every analysed upload."""
    files = [d for d in storage.list_datasets() if not pipeline.is_combined(d) and d["status"] == "ready"]
    if not files:
        raise HTTPException(400, "Upload and analyse at least one dataset first")
    d = pipeline.combined_dataset(create=True)
    return {"dataset_id": d["id"], "job_id": start_job("combine", pipeline.analyse, d["id"])}


@app.post("/api/datasets", dependencies=[Depends(require_access)])
def upload_dataset(file: UploadFile = File(...), name: str = Form(""), config: str = Form("{}")):
    try:
        cfg = json.loads(config or "{}")
    except ValueError:
        cfg = {}
    cfg.setdefault("theta", 0.5)
    did = storage.create_dataset(name or Path(file.filename).stem, file.filename, cfg)
    ext = _save_upload(file, pipeline.ds_dir(did) / f"raw{Path(file.filename).suffix.lower()}", DATA_EXT)
    jid = start_job("analyse", pipeline.analyse_then_combine, did)
    return {"dataset_id": did, "job_id": jid}


@app.get("/api/datasets/{did}", dependencies=[Depends(require_access)])
def get_dataset(did: str):
    d = storage.get_dataset(did)
    if not d:
        raise HTTPException(404, "Dataset not found")
    return d


@app.post("/api/datasets/{did}/config", dependencies=[Depends(require_access)])
async def update_config(did: str, request: Request):
    d = storage.get_dataset(did)
    if not d:
        raise HTTPException(404, "Dataset not found")
    body = await request.json()
    allowed = {"mapping_overrides", "primary_entity", "brand_terms", "exclude_terms", "owned_handles", "frame_terms",
               "theta", "ai_enrich", "ai_sample", "provider", "bot_min_authors"}
    if body.get("ai_enrich") and not is_known(body.get("provider")):
        raise HTTPException(400, "Choose which AI classifies the sample")
    cfg = {**d["config"], **{k: v for k, v in body.items() if k in allowed}}
    storage.update_dataset(did, config=cfg)
    return {"job_id": start_job("analyse", pipeline.analyse_then_combine, did)}


@app.get("/api/datasets/{did}/facts", dependencies=[Depends(require_access)])
def get_facts(did: str):
    try:
        return pipeline.load_facts(did)
    except FileNotFoundError:
        raise HTTPException(404, "Analysis not available yet")


def _rows_frame(did, which, reason, q, dataset=""):
    df = pipeline.load_frame(did)
    if dataset and "dataset" in df:
        df = df[df["dataset"] == dataset]
    if which == "excluded":
        df = df[~df["actionable"]]
        if reason:
            df = df[df["exclude_reason"] == reason]
    elif which == "actionable":
        df = df[df["actionable"]]
    elif which == "coverage":
        df = df[df["in_coverage"]]
    if q:
        df = df[df["text"].astype(str).str.contains(q, case=False, regex=False, na=False)]
    return df


@app.get("/api/datasets/{did}/rows", dependencies=[Depends(require_access)])
def get_rows(did: str, set: str = "all", reason: str = "", q: str = "", offset: int = 0, limit: int = 50,
             dataset: str = ""):
    df = _rows_frame(did, set, reason, q, dataset)
    cols = ["dataset", "source_row", "date", "platform", "entity", "author", "author_type", "sentiment", "engagement",
            "reach", "lenses", "emotion", "actionability", "exclude_reason", "text", "url"]
    page = df.iloc[offset: offset + min(limit, 200)]
    rows = []
    for _, r in page.iterrows():
        rows.append({c: (r[c].strftime("%Y-%m-%d %H:%M") if c == "date" and hasattr(r[c], "strftime") else
                         ({1.0: "Positive", 0.0: "Neutral", -1.0: "Negative"}.get(r[c], "Unscored") if c == "sentiment" else
                          (list(r[c]) if c == "lenses" else (None if (not isinstance(r[c], (list, str)) and str(r[c]) in ("nan", "NaT", "<NA>")) else
                           (float(r[c]) if c in ("engagement", "reach", "actionability", "source_row") else str(r[c]))))))
                     for c in cols if c in r})
    return {"total": int(len(df)), "rows": rows}


@app.get("/api/datasets/{did}/export", dependencies=[Depends(require_access)])
def export_rows(did: str, set: str = "all"):
    df = _rows_frame(did, set, "", "")
    out = df.drop(columns=[c for c in ("row_id",) if c in df]).copy()
    for c in ("lenses", "flags"):
        if c in out:
            out[c] = out[c].map(lambda L: "; ".join(L or []))
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    name = f"{storage.get_dataset(did)['name']}_{set}.csv".replace(" ", "_")
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.delete("/api/datasets/{did}", dependencies=[Depends(require_access)])
def delete_dataset(did: str):
    was_file = not pipeline.is_combined(storage.get_dataset(did) or {})
    storage.delete_dataset(did)
    shutil.rmtree(pipeline.ds_dir(did), ignore_errors=True)
    job = None
    if was_file and pipeline.combined_dataset():
        job = start_job("combine", lambda log: pipeline.refresh_combined(log))
    return {"ok": True, "job_id": job}


# ------------------------------------------------------------------ insights
@app.get("/api/datasets/{did}/insights", dependencies=[Depends(require_access)])
def get_insights(did: str):
    try:
        f = pipeline.load_facts(did)
    except FileNotFoundError:
        raise HTTPException(404, "Analysis not available yet")
    m = f.get("meta", {})
    return {"insights": f.get("insights") or [], "datasets": m.get("datasets") or [],
            "period": [m.get("period_start"), m.get("period_end")], "combined": bool(m.get("combined"))}


@app.post("/api/datasets/{did}/insights/explain", dependencies=[Depends(require_access)])
async def explain_insights(did: str, request: Request):
    body = await request.json()
    if not is_known(body.get("provider")):
        raise HTTPException(400, "Choose which AI explains the insights")
    d = storage.get_dataset(did)
    if not d or d["status"] != "ready":
        raise HTTPException(400, "Pick a dataset that has finished analysing")
    import anyio
    return await anyio.to_thread.run_sync(lambda: pipeline.explain_insights(did, body["provider"], body.get("question", "")))


# ------------------------------------------------------------------ reports
@app.post("/api/reports", dependencies=[Depends(require_access)])
async def create_report(request: Request):
    body = await request.json()
    did = body.get("dataset_id")
    d = storage.get_dataset(did or "")
    if not d or d["status"] != "ready":
        raise HTTPException(400, "Pick a dataset that has finished analysing")
    if not is_known(body.get("provider")):
        raise HTTPException(400, "Choose which AI writes the report (any connection listed in Settings)")
    get_provider(body.get("provider"))  # fail fast if that key is missing
    # one report format: the built-in layout; template_id is ignored
    jid = start_job("report", pipeline.generate_report, did, body.get("provider"), None, body.get("focus", ""))
    return {"job_id": jid}


@app.get("/api/reports", dependencies=[Depends(require_access)])
def list_reports(dataset_id: str = ""):
    return storage.list_reports(dataset_id or None)


@app.get("/api/reports/{rid}", dependencies=[Depends(require_access)])
def get_report(rid: str):
    r = storage.get_report(rid)
    if not r:
        raise HTTPException(404, "Report not found")
    r.pop("html", None)
    return r


@app.get("/api/reports/{rid}/html", dependencies=[Depends(require_access)])
def report_html(rid: str, download: int = 0):
    r = storage.get_report(rid)
    if not r:
        raise HTTPException(404, "Report not found")
    headers = {}
    if download:
        fname = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in r["title"])[:80].strip().replace(" ", "_")
        headers["Content-Disposition"] = f'attachment; filename="{fname or "report"}.html"'
    return HTMLResponse(r["html"], headers=headers)


@app.delete("/api/reports/{rid}", dependencies=[Depends(require_access)])
def delete_report(rid: str):
    storage.delete_report(rid)
    return {"ok": True}


# ------------------------------------------------------------------ templates
@app.post("/api/templates", dependencies=[Depends(require_access)])
def upload_template(file: UploadFile = File(...), dataset_id: str = Form(...), name: str = Form(""),
                    provider: str = Form("")):
    d = storage.get_dataset(dataset_id)
    if not d or d["status"] != "ready":
        raise HTTPException(400, "Pick a dataset that has finished analysing — the template is mapped to its fields")
    if not is_known(provider):
        raise HTTPException(400, "Choose which AI reads the sample")
    get_provider(provider)
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}{Path(file.filename).suffix.lower()}"
    _save_upload(file, dest, SAMPLE_EXT)
    named = dest.with_name(f"{dest.stem}_{Path(file.filename).name}")
    dest.rename(named)
    jid = start_job("template", pipeline.learn_template, named, name, dataset_id, provider)
    return {"job_id": jid}


@app.get("/api/templates", dependencies=[Depends(require_access)])
def list_templates():
    return storage.list_templates()


@app.get("/api/templates/{tid}", dependencies=[Depends(require_access)])
def get_template(tid: str):
    t = storage.get_template(tid)
    if not t:
        raise HTTPException(404, "Template not found")
    return t


@app.put("/api/templates/{tid}", dependencies=[Depends(require_access)])
async def update_template(tid: str, request: Request):
    from .reporting import sanitize_blueprint
    t = storage.get_template(tid)
    if not t:
        raise HTTPException(404, "Template not found")
    body = await request.json()
    bp = sanitize_blueprint(body.get("blueprint") or t["blueprint"])
    storage.save_template(body.get("name") or t["name"], t["source_filename"], bp, tid=tid)
    return storage.get_template(tid)


@app.delete("/api/templates/{tid}", dependencies=[Depends(require_access)])
def delete_template(tid: str):
    storage.delete_template(tid)
    return {"ok": True}


# ------------------------------------------------------------------ chat
@app.get("/api/chat/{did}", dependencies=[Depends(require_access)])
def chat_history(did: str):
    return storage.list_chat(did)


@app.delete("/api/chat/{did}", dependencies=[Depends(require_access)])
def chat_clear(did: str):
    storage.clear_chat(did)
    return {"ok": True}


@app.post("/api/chat/{did}", dependencies=[Depends(require_access)])
async def chat_ask(did: str, request: Request):
    body = await request.json()
    q = (body.get("question") or "").strip()
    if not q:
        raise HTTPException(400, "Type a question first")
    d = storage.get_dataset(did)
    if not d or d["status"] != "ready":
        raise HTTPException(400, "Pick a dataset that has finished analysing")
    import anyio
    if body.get("provider") and not is_known(body["provider"]):
        raise HTTPException(400, "That AI connection no longer exists. Pick another one.")
    df, facts, raw = pipeline.load_frame(did), pipeline.load_facts(did), pipeline.load_raw(did)
    return await anyio.to_thread.run_sync(lambda: chat.answer(did, q, body.get("provider"), df, facts, raw))


@app.get("/api/datasets/{did}/fields", dependencies=[Depends(require_access)])
def fields(did: str):
    return query_engine.field_profile(query_engine.prepare(pipeline.load_frame(did), pipeline.load_raw(did)))


# ------------------------------------------------------------------ static
@app.get("/api/health")
def health():
    return {"ok": True}


STATIC = BASE_DIR / "static"


class FreshStatic(StaticFiles):
    """Browsers must re-check app.js / app.css after every deploy (an old cached script breaks the new page)."""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", FreshStatic(directory=STATIC), name="static")


def _asset_version() -> str:
    return str(int(max((STATIC / f).stat().st_mtime for f in ("app.js", "app.css", "index.html"))))


@app.get("/")
def index():
    # version stamp on the script and styles, so a new deploy is never mixed with an old cached file
    v = _asset_version()
    page = (STATIC / "index.html").read_text(encoding="utf-8") \
        .replace('/static/app.js"', f'/static/app.js?v={v}"').replace('/static/app.css"', f'/static/app.css?v={v}"')
    return HTMLResponse(page, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
