"""Dynamic insights: findings discovered from whatever data was shared.

Every insight is computed in Python from the rows (the model never invents figures). Which insights appear
depends on the data: dates → trend and shift checks; several datasets → cross-dataset comparison and overlap;
several brands → brand gaps; extra columns in the upload (any column the mapper did not use) → the values of
those columns that stand out on sentiment, volume or engagement.

Each insight: {id, category, title, text, severity (high|medium|low|info), value, base, evidence?, ask}
`ask` is a follow-up question the user can send straight to the chat.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

from .taxonomy import as_text

SEV_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
MIN_GROUP = 25          # smallest group size worth calling out
STOP = set("""a an the and or but if of to in on at for from by with about as is are was were be been it its this that
these those i me my we our you your he she they them their not no so do does did have has had will would can could
just very too also than then there here what when where which who why how rt amp via http https www com co in""".split())


def _pct(a, b, d=1):
    return round(100.0 * a / b, d) if b else None


def _neg_share(s: pd.Series):
    sc = s.dropna()
    return _pct(int((sc == -1).sum()), len(sc)) if len(sc) else None


def _fmt(n):
    try:
        n = float(n)
    except (TypeError, ValueError):
        return str(n)
    return f"{int(round(n)):,}" if abs(n) >= 100 or n == int(n) else f"{n:,.1f}"


def _ins(out, id_, category, title, text, severity="info", value=None, base=None, evidence=None, ask=None, score=0.0):
    out.append({"id": id_, "category": category, "title": title, "text": text, "severity": severity,
                "value": value, "base": base, "evidence": evidence, "ask": ask, "_score": float(score)})


# ====================================================================== main
def build(df: pd.DataFrame, facts: dict, raw: pd.DataFrame | None = None, limit: int = 24,
          skip_columns: set | None = None) -> list:
    out: list = []
    cov = df[df["in_coverage"]] if "in_coverage" in df else df
    for fn in (_data_scope, _datasets, _overlap, _trend, _sentiment_shift, _brands, _platform_shift,
               _engagement_concentration, _authors, _rising_terms, _lenses, _spikes, _countries):
        try:
            fn(out, df, cov, facts)
        except Exception as e:  # one failing check must not stop the others
            out.append({"id": f"err_{fn.__name__}", "category": "Note", "title": "Check skipped",
                        "text": f"{fn.__name__.strip('_')} could not run on this data ({e}).", "severity": "info",
                        "_score": -1})
    try:
        _extra_columns(out, df, cov, raw, skip_columns or set())
    except Exception as e:
        out.append({"id": "err_extra", "category": "Note", "title": "Check skipped",
                    "text": f"Extra-column scan could not run ({e}).", "severity": "info", "_score": -1})
    out.sort(key=lambda x: (SEV_ORDER.get(x["severity"], 9), -x.get("_score", 0)))
    for x in out:
        x.pop("_score", None)
    return out[:limit]


# ====================================================================== checks
def _data_scope(out, df, cov, facts):
    total = len(df)
    excl = df.loc[~df["actionable"], "exclude_reason"].value_counts() if "actionable" in df else pd.Series(dtype=int)
    top = excl.index[0] if len(excl) else None
    txt = (f"All {total:,} rows are kept. {len(cov):,} count as relevant coverage and "
           f"{int(df['actionable'].sum()):,} as actionable opinion.")
    if top:
        txt += f" The largest excluded group is '{top}' ({int(excl.iloc[0]):,} rows, {_pct(excl.iloc[0], total)}%) — still searchable."
    sev = "medium" if top and excl.iloc[0] / max(total, 1) > 0.3 else "info"
    _ins(out, "scope", "Data", f"{total:,} rows analysed, none deleted", txt, sev, value=f"{total:,}", base="all rows",
         evidence={"columns": ["Group", "Rows"], "rows": [["Coverage", len(cov)], ["Actionable", int(df["actionable"].sum())]]
                   + [[f"Excluded · {k}", int(v)] for k, v in excl.items()]},
         ask="Show the excluded rows by reason with examples", score=1)


def _datasets(out, df, cov, facts):
    if "dataset" not in df or df["dataset"].nunique() < 2:
        return
    rows = []
    for name, sub in df.groupby("dataset", sort=False):
        c = sub[sub["in_coverage"]]
        rows.append([name, len(sub), len(c), _neg_share(c["sentiment"]),
                     int(c["engagement"].sum()), str(sub["date"].min())[:10] if sub["date"].notna().any() else "—",
                     str(sub["date"].max())[:10] if sub["date"].notna().any() else "—"])
    rows.sort(key=lambda r: -r[1])
    big = rows[0]
    _ins(out, "datasets", "Combined data", f"{len(rows)} datasets combined into {len(df):,} rows",
         f"'{big[0]}' is the largest source with {big[1]:,} rows ({_pct(big[1], len(df))}%). "
         + "; ".join(f"{r[0]}: {r[1]:,}" for r in rows[1:6]) + ".",
         "info", value=str(len(rows)), base="all rows",
         evidence={"columns": ["Dataset", "Rows", "Coverage", "Negative %", "Engagement", "From", "To"], "rows": rows},
         ask="Compare the datasets on volume, negative share and engagement", score=5)
    scored = [r for r in rows if r[3] is not None and r[2] >= MIN_GROUP]
    if len(scored) >= 2:
        hi, lo = max(scored, key=lambda r: r[3]), min(scored, key=lambda r: r[3])
        gap = round(hi[3] - lo[3], 1)
        if gap >= 5:
            _ins(out, "datasets_neg_gap", "Combined data", f"'{hi[0]}' is far more negative than '{lo[0]}'",
                 f"Negative share is {hi[3]}% in '{hi[0]}' against {lo[3]}% in '{lo[0]}' — a {gap}-point gap. "
                 "Check whether the sources cover different channels, periods or brands before pooling the figures.",
                 "high" if gap >= 15 else "medium", value=f"{gap} pts", base="coverage",
                 ask=f"Why is {hi[0]} more negative than {lo[0]}?", score=gap)


def _overlap(out, df, cov, facts):
    if "dataset" not in df or df["dataset"].nunique() < 2 or df["url"].isna().all():
        return
    u = df[df["url"].notna() & (df["url"].astype(str).str.len() > 8)]
    per = u.groupby("url")["dataset"].nunique()
    shared = per[per > 1]
    if not len(shared):
        _ins(out, "overlap", "Combined data", "No item appears in more than one dataset",
             "The shared datasets do not overlap by URL, so combining them adds coverage rather than repeating it.",
             "info", value="0", base="rows with a URL", score=0.5)
        return
    n = int(len(shared))
    rows_in = int(u["url"].isin(shared.index).sum())
    _ins(out, "overlap", "Combined data", f"{n:,} items appear in more than one dataset",
         f"{n:,} URLs ({rows_in:,} rows) are present in two or more of the shared files. They are kept; the copies "
         "after the first are marked 'Duplicate' so they are not double-counted in coverage figures.",
         "medium" if n / max(per.size, 1) > 0.1 else "low", value=f"{n:,}", base="rows with a URL",
         ask="Which items appear in more than one dataset?", score=n / max(per.size, 1) * 10)


def _trend(out, df, cov, facts):
    d = cov[cov["date"].notna()]
    if d.empty:
        return
    span = (d["date"].max() - d["date"].min()).days
    if span < 13:
        return
    win = 7 if span < 120 else 30
    end = d["date"].max().normalize() + pd.Timedelta(days=1)
    last = d[d["date"] >= end - pd.Timedelta(days=win)]
    prev = d[(d["date"] < end - pd.Timedelta(days=win)) & (d["date"] >= end - pd.Timedelta(days=2 * win))]
    if len(prev) < 10:
        return
    ch = _pct(len(last) - len(prev), len(prev))
    if ch is None or abs(ch) < 15:
        _ins(out, "trend", "Trend", f"Volume is stable over the last {win} days",
             f"{len(last):,} items in the last {win} days against {len(prev):,} in the {win} days before ({ch:+}%).",
             "info", value=f"{ch:+}%", base="coverage", score=0.2)
        return
    up = ch > 0
    _ins(out, "trend", "Trend", f"Volume {'up' if up else 'down'} {abs(ch)}% in the last {win} days",
         f"{len(last):,} items in the last {win} days against {len(prev):,} in the previous {win} days.",
         "medium" if abs(ch) >= 50 else "low", value=f"{ch:+}%", base="coverage",
         ask=f"What is driving the {'rise' if up else 'drop'} in volume over the last {win} days?", score=abs(ch) / 10)


def _sentiment_shift(out, df, cov, facts):
    d = cov[cov["date"].notna() & cov["sentiment"].notna()]
    if len(d) < 60:
        return
    mid = d["date"].min() + (d["date"].max() - d["date"].min()) / 2
    a, b = d[d["date"] < mid], d[d["date"] >= mid]
    if len(a) < 30 or len(b) < 30:
        return
    na, nb = _neg_share(a["sentiment"]), _neg_share(b["sentiment"])
    if na is None or nb is None:
        return
    diff = round(nb - na, 1)
    if abs(diff) < 3:
        return
    worse = diff > 0
    _ins(out, "sent_shift", "Sentiment", f"Negative share {'rose' if worse else 'fell'} {abs(diff)} points",
         f"In the second half of the period {nb}% of scored items were negative, against {na}% in the first half "
         f"(split at {str(mid)[:10]}).", ("high" if diff >= 8 else "medium") if worse else "low",
         value=f"{diff:+} pts", base="coverage, sentiment-scored",
         ask="Which topics and posts pushed negative sentiment up in the second half?" if worse
         else "What improved sentiment in the second half?", score=abs(diff))


def _brands(out, df, cov, facts):
    peers = facts.get("peers") or []
    peers = [p for p in peers if p.get("items", 0) >= MIN_GROUP and p.get("neg_share_pct") is not None]
    if len(peers) < 2:
        return
    worst = max(peers, key=lambda p: p["neg_share_pct"])
    avg = np.mean([p["neg_share_pct"] for p in peers])
    gap = round(worst["neg_share_pct"] - avg, 1)
    if gap >= 3:
        _ins(out, "brand_gap", "Brands", f"{worst['entity']} has the highest negative share",
             f"{worst['neg_share_pct']}% of its scored items are negative against a {round(avg, 1)}% average across "
             f"{len(peers)} brands ({worst['items']:,} items, {worst['share_of_voice_pct']}% share of voice).",
             "high" if gap >= 10 else "medium", value=f"{worst['neg_share_pct']}%", base="coverage",
             evidence={"columns": ["Brand", "Items", "Share of voice %", "Negative %"],
                       "rows": [[p["entity"], p["items"], p["share_of_voice_pct"], p["neg_share_pct"]] for p in peers[:10]]},
             ask=f"Why is {worst['entity']} more negative than the other brands?", score=gap)
    lead = max(peers, key=lambda p: p["share_of_voice_pct"] or 0)
    _ins(out, "sov", "Brands", f"{lead['entity']} leads share of voice",
         f"{lead['entity']} accounts for {lead['share_of_voice_pct']}% of coverage ({lead['items']:,} items).",
         "info", value=f"{lead['share_of_voice_pct']}%", base="coverage", score=0.5)


def _platform_shift(out, df, cov, facts):
    d = cov[cov["date"].notna()]
    if len(d) < 80 or d["platform"].nunique() < 2:
        return
    mid = d["date"].min() + (d["date"].max() - d["date"].min()) / 2
    a = d[d["date"] < mid]["platform"].value_counts(normalize=True) * 100
    b = d[d["date"] >= mid]["platform"].value_counts(normalize=True) * 100
    ch = (b.reindex(a.index.union(b.index), fill_value=0) - a.reindex(a.index.union(b.index), fill_value=0)).round(1)
    if not len(ch):
        return
    p = ch.abs().idxmax()
    if abs(ch[p]) < 5:
        return
    _ins(out, "platform_shift", "Channels", f"{p} {'gained' if ch[p] > 0 else 'lost'} {abs(ch[p])} points of share",
         f"{p} went from {round(a.get(p, 0), 1)}% to {round(b.get(p, 0), 1)}% of items between the first and second "
         "half of the period.", "low", value=f"{ch[p]:+} pts", base="coverage",
         ask=f"What changed on {p} in the second half of the period?", score=abs(ch[p]) / 3)
    by = cov.groupby("platform")["sentiment"].agg(lambda s: _neg_share(s))
    cnt = cov["platform"].value_counts()
    by = by[cnt.reindex(by.index).fillna(0) >= MIN_GROUP].dropna()
    if len(by) >= 2:
        worst = by.idxmax()
        overall = _neg_share(cov["sentiment"]) or 0
        if by[worst] - overall >= 5:
            _ins(out, "platform_neg", "Channels", f"{worst} is the most negative channel",
                 f"{by[worst]}% negative on {worst} ({int(cnt[worst]):,} items) against {overall}% overall.",
                 "medium", value=f"{by[worst]}%", base="coverage",
                 ask=f"Show the most engaged negative posts on {worst}", score=by[worst] - overall)


def _engagement_concentration(out, df, cov, facts):
    e = cov["engagement"].fillna(0).astype(float)
    if e.sum() <= 0 or len(e) < 50:
        return
    k = max(1, int(math.ceil(len(e) * 0.01)))
    share = _pct(e.nlargest(k).sum(), e.sum())
    if share is None or share < 30:
        return
    top = cov.loc[e.nlargest(3).index]
    _ins(out, "eng_conc", "Engagement", f"Top 1% of items drive {share}% of engagement",
         f"{k:,} items out of {len(e):,} carry {share}% of all engagement — a few posts set the conversation.",
         "medium" if share >= 50 else "low", value=f"{share}%", base="coverage",
         evidence={"columns": ["Date", "Platform", "Author", "Engagement", "Text"],
                   "rows": [[str(r["date"])[:10], r["platform"], str(r["author"]), int(r["engagement"]),
                             str(r["text"])[:140]] for _, r in top.iterrows()]},
         ask="Show the 10 most engaged posts and their sentiment", score=share / 10)


def _authors(out, df, cov, facts):
    neg = cov[cov["sentiment"] == -1]
    if len(neg) < 30:
        return
    vc = neg["author"].astype(str).value_counts()
    vc = vc[~vc.index.isin(["Unknown", "nan", ""])]
    if not len(vc):
        return
    top10 = _pct(vc.head(10).sum(), len(neg))
    if top10 and top10 >= 15:
        _ins(out, "neg_authors", "Authors", f"10 authors write {top10}% of negative items",
             f"The most active is {vc.index[0]} with {int(vc.iloc[0]):,} negative items. Concentrated criticism can be "
             "answered directly; check for coordinated posting.", "medium" if top10 >= 30 else "low",
             value=f"{top10}%", base="negative coverage",
             evidence={"columns": ["Author", "Negative items"], "rows": [[a, int(v)] for a, v in vc.head(10).items()]},
             ask="Who are the most active negative authors and what do they say?", score=top10 / 5)


def _tokens(s: pd.Series) -> pd.Series:
    return as_text(s).str.lower().str.replace(r"https?://\S+|[@#]\w+", " ", regex=True) \
        .str.findall(r"[a-zऀ-ॿ]{4,}")


def _rising_terms(out, df, cov, facts):
    d = cov[cov["date"].notna()]
    if len(d) < 150:
        return
    span = (d["date"].max() - d["date"].min()).days
    if span < 14:
        return
    win = 7 if span < 120 else 30
    cut = d["date"].max() - pd.Timedelta(days=win)
    brand = {w for e in d["entity"].dropna().unique() for w in re.findall(r"[a-z]+", str(e).lower())}
    tok_last = _tokens(d.loc[d["date"] > cut, "text"]).explode().dropna()
    tok_prev = _tokens(d.loc[d["date"] <= cut, "text"]).explode().dropna()
    if len(tok_last) < 200 or len(tok_prev) < 200:
        return
    bad = STOP | brand
    a = tok_last[~tok_last.isin(bad)].value_counts()
    b = tok_prev[~tok_prev.isin(bad)].value_counts()
    a = a[a >= 8]
    if not len(a):
        return
    rate_a = a / len(tok_last)
    rate_b = (b.reindex(a.index).fillna(0) + 1) / len(tok_prev)
    lift = (rate_a / rate_b).sort_values(ascending=False).head(6)
    lift = lift[lift >= 2]
    if not len(lift):
        return
    terms = list(lift.index)
    _ins(out, "rising_terms", "Topics", f"New talking points: {', '.join(terms[:3])}",
         f"These words are used far more in the last {win} days than before: "
         + ", ".join(f"'{t}' ({round(lift[t], 1)}×, {int(a[t])} mentions)" for t in terms) + ".",
         "medium", value=f"{round(lift.iloc[0], 1)}×", base="coverage text",
         ask=f"What are people saying about '{terms[0]}' recently?", score=float(lift.iloc[0]))


def _lenses(out, df, cov, facts):
    L = [r for r in (facts.get("lenses") or []) if r.get("volume")]
    rising = [r for r in L if r.get("momentum") == "Rising"]
    for r in rising[:2]:
        _ins(out, f"lens_{r['lens']}", "Perception", f"'{r['lens']}' is rising",
             f"{r['volume']:,} actionable comments, {r.get('neg_pct')}% negative, "
             f"{r.get('last_week_vs_baseline_x') or '—'}× its baseline last week. {r.get('denotes', '')}",
             "high" if (r.get("neg_pct") or 0) >= 40 else "medium", value=f"{r['volume']:,}", base="actionable",
             ask=f"Give examples of recent posts about {r['lens']}", score=(r.get("priority") or 0) * 10)
    if L and not rising:
        top = L[0]
        _ins(out, "lens_top", "Perception", f"Top priority lens: {top['lens']}",
             f"{top['volume']:,} actionable comments ({top.get('share_pct')}%), {top.get('neg_pct')}% negative, "
             f"momentum {str(top.get('momentum', '')).lower()}.", "low", value=f"{top['volume']:,}", base="actionable",
             ask=f"What drives the {top['lens']} conversation?", score=1)


def _spikes(out, df, cov, facts):
    S = facts.get("spikes") or []
    if not S:
        return
    big = max(S, key=lambda s: s["peak_to_mean"])
    _ins(out, "spike", "Events", f"Biggest spike on {big['date']}: {big['peak_to_mean']}× normal",
         f"{big['items']:,} items that day, {big.get('neg_share_pct')}% negative. Top terms: "
         f"{', '.join(big.get('top_terms', [])[:5])}.", "high" if (big.get("neg_share_pct") or 0) >= 40 else "medium",
         value=f"{big['peak_to_mean']}×", base="focus-brand coverage",
         ask=f"What happened on {big['date']}?", score=big["peak_to_mean"])


def _countries(out, df, cov, facts):
    c = cov["country"].astype(str)
    c = c[~c.isin(["Unknown", "nan", ""])]
    if c.nunique() < 2 or len(c) < 50:
        return
    vc = c.value_counts()
    _ins(out, "geo", "Geography", f"{vc.index[0]} accounts for {_pct(vc.iloc[0], len(c))}% of located items",
         f"{c.nunique()} countries appear. Top three: " + ", ".join(f"{k} {_pct(v, len(c))}%" for k, v in vc.head(3).items()) + ".",
         "info", value=f"{_pct(vc.iloc[0], len(c))}%", base="coverage with a country", score=0.3)


# ====================================================================== extra columns in the upload
def _extra_columns(out, df, cov, raw, skip):
    """Any original column the mapper didn't use: find values that stand out."""
    if raw is None or raw.empty or len(raw) != len(df):
        return
    used = {str(c).lower() for c in skip}
    found = 0
    overall_neg = _neg_share(cov["sentiment"])
    cidx = cov.index
    for col in raw.columns:
        if found >= 4:
            break
        s = raw[col]
        name = str(col)
        if name.lower() in used or re.search(r"url|link|id$|_id|uuid|hash|text|content|title|snippet|body|date|time|"
                                             r"indexed|published|author|handle|name$|sentiment|followers|reach|engagement",
                                             name, re.I):
            continue
        nn = s.notna().sum()
        if nn < max(50, 0.3 * len(s)):
            continue
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() > 0.9 and num.nunique() > 10:
            sub = pd.DataFrame({"v": num.loc[cidx], "s": cov["sentiment"]}).dropna()
            if len(sub) < 60 or sub["s"].nunique() < 2:
                continue
            neg_m, pos_m = sub.loc[sub["s"] == -1, "v"].mean(), sub.loc[sub["s"] == 1, "v"].mean()
            if pd.isna(neg_m) or pd.isna(pos_m) or (neg_m == 0 and pos_m == 0):
                continue
            rel = abs(neg_m - pos_m) / max(abs(pos_m), abs(neg_m), 1e-9)
            if rel >= 0.25:
                found += 1
                _ins(out, f"col_{name}", "Your columns", f"'{name}' differs between negative and positive items",
                     f"Average {name} is {_fmt(neg_m)} on negative items against {_fmt(pos_m)} on positive items.",
                     "low", value=f"{round(rel * 100)}%", base="coverage", ask=f"Break down {name} by sentiment",
                     score=rel * 3)
            continue
        vals = s.astype("string")
        nun = vals.nunique()
        if nun < 2 or nun > 40:
            continue
        g = pd.DataFrame({"v": vals.loc[cidx], "s": cov["sentiment"]}).dropna(subset=["v"])
        if len(g) < 60:
            continue
        cnt = g["v"].value_counts()
        neg = g.groupby("v")["s"].agg(_neg_share)
        neg = neg[cnt.reindex(neg.index) >= MIN_GROUP].dropna()
        if overall_neg is not None and len(neg) >= 2:
            v = (neg - overall_neg).abs().idxmax()
            gap = round(neg[v] - overall_neg, 1)
            if abs(gap) >= 8:
                found += 1
                _ins(out, f"col_{name}", "Your columns",
                     f"{name} = '{v}' is {'more' if gap > 0 else 'less'} negative than average",
                     f"{neg[v]}% negative where {name} is '{v}' ({int(cnt[v]):,} items) against {overall_neg}% overall.",
                     "medium" if abs(gap) >= 15 else "low", value=f"{gap:+} pts", base="coverage",
                     evidence={"columns": [name, "Items", "Negative %"],
                               "rows": [[k, int(cnt[k]), neg[k]] for k in neg.sort_values(ascending=False).index[:10]]},
                     ask=f"Break down negative share by {name}", score=abs(gap) / 2)
                continue
        top = cnt.index[0]
        if cnt.iloc[0] / len(g) >= 0.5 and nun >= 3:
            found += 1
            _ins(out, f"col_{name}", "Your columns", f"Half the items have {name} = '{top}'",
                 f"'{top}' covers {_pct(cnt.iloc[0], len(g))}% of items with a {name} value.",
                 "info", value=f"{_pct(cnt.iloc[0], len(g))}%", base="coverage", ask=f"Break down items by {name}",
                 score=0.4)


# ====================================================================== AI explanation
EXPLAIN_SYSTEM = """You are a senior data analyst. You receive insights that were computed from the user's shared
datasets (combined where several were shared). Write a short briefing:
1. A one-line headline.
2. "What the data shows": the 4-6 most important points, each a bold claim followed by the evidence.
3. "Connections": where insights reinforce or contradict each other (e.g. a dataset gap explained by a channel mix).
4. "What to do next": 3-4 concrete actions.
Use ONLY figures that appear in the INPUT. Never invent numbers, names or events. Plain business English, Markdown,
no tables longer than 6 rows. Reply in the user's language if a question is given in another language."""


def explain(provider, facts: dict, question: str = "") -> str:
    ins = facts.get("insights") or []
    m = facts.get("meta", {})
    payload = {"period": [m.get("period_start"), m.get("period_end")], "focus_brand": m.get("primary_entity"),
               "datasets": m.get("datasets"), "overview": facts.get("overview"), "data_health": {
                   k: (facts.get("data_health") or {}).get(k) for k in ("total_ingested", "coverage_items",
                                                                          "actionable_items", "excluded_by_reason")},
               "insights": [{k: v for k, v in i.items() if k != "ask"} for i in ins]}
    q = f"\n\nThe user also asks: {question}" if question else ""
    return provider.complete(EXPLAIN_SYSTEM, [{"type": "text", "text": "INPUT:\n" + json.dumps(payload, default=str) + q}],
                             max_tokens=2500)
