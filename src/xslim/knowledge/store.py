"""Offline, scoped L3 evidence and reversible recommendation revisions."""

import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .catalog import PRECISIONS, ROLES, ROUTES, make_draft, match_recipes

_MODES = ("shared_local", "project", "isolated")
_METRICS = {"task", "numeric", "operator", "block", "latency", "memory"}
_NAMES = {"accuracy", "bbox_map_50_95", "top1", "top5", "map", "miou", "cer", "wer", "cosine", "nmse", "worst_nmse", "mse", "p50_ms",
          "p95_ms", "latency_ms", "peak_bytes"}
_STATES = ("recommended", "observed", "recheck", "candidate")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS local_key (id INTEGER PRIMARY KEY, secret BLOB NOT NULL);
INSERT OR IGNORE INTO local_key VALUES (1, randomblob(32));
CREATE TABLE IF NOT EXISTS facts (
    fact INTEGER PRIMARY KEY,
    experiment TEXT NOT NULL,
    digest TEXT NOT NULL,
    topic TEXT NOT NULL,
    model TEXT NOT NULL,
    outcome TEXT NOT NULL,
    UNIQUE(experiment, digest)
);
CREATE TABLE IF NOT EXISTS revisions (
    rev INTEGER PRIMARY KEY,
    topic TEXT NOT NULL,
    parent INTEGER,
    fact INTEGER,
    summary TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS by_topic ON revisions(topic, rev);
"""


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(key, obj):
    return hmac.new(key, _json(obj).encode(), hashlib.sha256).hexdigest()


def _number(value):
    return (type(value) is float and math.isfinite(value)) or (type(value) is int and value.bit_length() <= 1023)


def _identity(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {field}")
    return value


def _measure(data):
    if not isinstance(data, dict):
        return None
    n, value, protocol = data.get("sample_count"), data.get("value"), data.get("protocol_id")
    if type(n) is int and n > 0 and _number(value) and isinstance(protocol, str) and protocol.strip():
        return n, protocol, value
    return None


def _observation(event, key):
    """Keep only classified facts and keyed identities. Never persist the caller's free text."""
    if not isinstance(event, dict):
        raise ValueError("Expected one observation object")
    fields = ("route", "pattern", "role", "previous", "use", "metric", "direction")
    topic = {name: _identity(event.get(name), name) for name in fields}
    if topic["role"] not in ROLES.get(topic["pattern"], ()):
        raise ValueError("Unknown structural pattern or role")
    choices = {topic["previous"], topic["use"]}
    if (topic["route"] not in ROUTES or len(choices) != 2 or not choices <= PRECISIONS or
            (topic["route"] == "none" and "int8" in choices)):
        raise ValueError("Invalid route or precision change")
    if topic["metric"] not in _METRICS or topic["direction"] not in {"maximize", "minimize"}:
        raise ValueError("Unknown metric kind or direction")
    model = _identity(event.get("model_fingerprint"), "model_fingerprint").lower()
    if not re.fullmatch("[a-f0-9]{64}", model):
        raise ValueError("model_fingerprint must be a SHA256 hex digest")
    metric = _identity(event.get("metric_name"), "metric_name").lower()
    expected = {"worst_nmse": "minimize", "nmse": "minimize", "mse": "minimize", "cosine": "maximize"}
    if metric in expected and (topic["metric"] == "task" or topic["direction"] != expected[metric]):
        raise ValueError("Invalid numeric evidence class or direction")
    if topic["metric"] in {"latency", "memory"} and topic["direction"] != "minimize":
        raise ValueError("Expected a minimizing device metric")
    environment = _identity(event.get("environment"), "environment")
    topic["metric_name"] = metric if metric in _NAMES else "custom"
    topic["metric_key"] = _digest(key, metric)
    topic["environment_key"] = _digest(key, environment)
    baseline, candidate = _measure(event.get("baseline")), _measure(event.get("candidate"))
    tolerance = event.get("tolerance", 0)
    if not _number(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")
    topic["tolerance_key"] = _digest(key, tolerance)
    status = event.get("status")
    if status not in ("ok", "pending", "timeout", "invalid", "failed", "offline"):
        raise ValueError("Unknown measurement status")
    outcome = "invalid"
    if status == "ok" and baseline and candidate and baseline[:2] == candidate[:2]:
        delta = candidate[2] - baseline[2]
        if topic["direction"] == "minimize":
            delta = -delta
        outcome = "positive" if delta > tolerance else "negative" if delta < -tolerance else "tie"
    trial = [_identity(event.get(f), f) for f in ("run_id", "trial_id")]
    experiment = _digest(key, [trial, topic["metric"], metric, topic["environment_key"]])
    digest = _digest(key, [topic, model, baseline, candidate, status])
    return _json(topic), (experiment, digest, _digest(key, model), outcome)


def _summary(db, topic, parent, fact):
    # Follow the selected branch only. A trial ID reused with a different result
    # stays quarantined even after a rollback, including its original revision.
    rows = db.execute("""
        WITH RECURSIVE branch(parent, fact) AS (
            SELECT ?, ?
            UNION ALL SELECT r.parent, r.fact FROM revisions r JOIN branch b ON b.parent=r.rev
        )
        SELECT DISTINCT f.experiment, f.model, f.outcome,
            f.outcome<>'invalid' AND EXISTS(SELECT 1 FROM facts c WHERE c.experiment=f.experiment
                 AND c.digest<>f.digest AND c.outcome<>'invalid')
        FROM branch JOIN facts f ON f.fact=branch.fact
    """, (parent, fact))
    positive, negative, conflicts = set(), set(), set()
    invalid = ties = 0
    for exp, model, outcome, conflict in rows:
        if conflict:
            conflicts.add(exp)
        elif outcome == "positive":
            positive.add(model)
        elif outcome == "negative":
            negative.add(model)
        elif outcome == "tie":
            ties += 1
        else:
            invalid += 1
    if conflicts or negative:
        status = "recheck"
    elif len(positive) > 1:
        status = "recommended"
    else:
        status = "observed" if positive else "candidate"
    return dict(json.loads(topic), status=status, positive_models=len(positive), negative_models=len(negative),
                ties=ties, invalid=invalid, conflicts=len(conflicts))


def _experience(entry, zh=False):
    subject = f"{entry['pattern']} / {entry['role']}"
    change = f"{entry['previous']} → {entry['use']}"
    if zh:
        title = f"{subject} 的精度对照"
        body = (f"在 {entry['route']} 路线下，对照 {change}。仅适用于已匹配的结构角色。"
                f"证据类型为 {entry['metric']}，指标为 {entry['metric_name']}。"
                "固定其余配置、评测样本、预处理与执行环境，比较新旧方案。"
                "若效果未复现或目标设备开销超限，保留原方案并登记反例。"
                "该条目尚未独立评审，不能代替新模型的验收。")
    else:
        title = f"Precision comparison for {subject}"
        body = (f"Compare {change} in the {entry['route']} route for the matched structural role. "
                f"Evidence covers {entry['metric']} with metric {entry['metric_name']}. "
                "Hold other settings, samples, preprocessing and the execution environment fixed. "
                "Keep the previous plan and record a counterexample if results fail to transfer or exceed budget. "
                "This draft needs independent review and a fresh evaluation on each model.")
    return f'---\ntype: Optimization\ntitle: "{title}"\nstatus: draft\n---\n\n# {title}\n\n{body}\n'


def _draft_files(entry):
    files = {"experience.md": _experience(entry), "experience_zh.md": _experience(entry, zh=True)}
    if entry["status"] in {"recommended", "observed"}:
        files["recipe.json"] = json.dumps(make_draft(entry), indent=2, ensure_ascii=False) + "\n"
    return files


def _head(db, identity, revision=None):
    result = db.execute("""
        SELECT rev, topic, summary FROM revisions WHERE topic=? AND (? IS NULL OR rev=?)
        ORDER BY rev DESC LIMIT 1
    """, (identity, revision, revision)).fetchone()
    if result is None:
        raise ValueError("Unknown entry or revision")
    return dict(json.loads(result[2]), id=result[1], revision=result[0])


def _revise(db, root, identity, topic, parent, fact):
    entry = _summary(db, topic, parent, fact)
    cursor = db.execute("INSERT INTO revisions(topic,parent,fact,summary) VALUES (?,?,?,?)",
                        (identity, parent, fact, _json(entry)))
    entry.update(id=identity, revision=cursor.lastrowid)
    for name, data in _draft_files(entry).items():
        folder = root / "local" / ("recipes" if name.endswith(".json") else "experience")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = folder / (hashlib.sha256(data.encode()).hexdigest() + Path(name).suffix)
        if not target.exists() or target.read_bytes() != data.encode():
            # Single writer under BEGIN IMMEDIATE. Incomplete files never become active.
            tmp = target.with_suffix(".tmp")
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(target)
    return entry


class KnowledgeStore:
    """Learn local recommendations. Explicit project and isolated modes narrow visibility."""

    def __init__(self, mode="shared_local", *, home=None, project=None, readonly=False):
        preference = os.getenv("XSLIM_KNOWLEDGE_MODE", _MODES[0])
        self.mode = _MODES[max(_MODES.index(preference), _MODES.index(mode))]
        self.readonly = readonly
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        self.root = Path(home or os.getenv("XSLIM_KNOWLEDGE_HOME") or base / "xslim" / "knowledge")
        if self.mode == "project":
            if not project:
                raise ValueError("Project mode requires the project root")
            scope = hashlib.sha256(os.fsencode(Path(project).resolve())).hexdigest()
            self.root = self.root / "projects" / scope
        self.db_path = self.root / "knowledge.db"

    def _writer(self):
        if self.readonly or self.mode == "isolated":
            raise ValueError("Knowledge writes disabled")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(str(self.db_path))
        try:
            db.executescript(_SCHEMA)
            db.execute("BEGIN IMMEDIATE")
        except Exception:
            db.close()
            raise
        return db

    def record(self, event):
        """Append one paired observation and recompute its local recommendation."""
        if self.mode == "isolated":
            return {"state": "disabled"}
        with closing(self._writer()) as db, db:
            key = db.execute("SELECT secret FROM local_key WHERE id=1").fetchone()[0]
            topic, (exp, digest, model, outcome) = _observation(event, key)
            identity = _digest(key, topic)
            previous = dict(db.execute("SELECT digest,topic FROM facts WHERE experiment=?", (exp,)))
            if digest in previous:
                return _head(db, identity)
            new_fact = db.execute("INSERT INTO facts(experiment,digest,topic,model,outcome) VALUES (?,?,?,?,?)",
                                  (exp, digest, identity, model, outcome)).lastrowid
            for other in set(previous.values()) - {identity}:
                old = _head(db, other)
                _revise(db, self.root, other, _json(_topic_fields(old)), old["revision"], None)
            parent = db.execute("SELECT MAX(rev) FROM revisions WHERE topic=?", (identity,)).fetchone()[0]
            return _revise(db, self.root, identity, topic, parent, new_fact)

    def search(self, *, route=None, pattern=None, role=None, metric=None, metric_name=None, environment=None):
        if self.mode == "isolated" or not self.db_path.exists():
            return []
        with closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            key = db.execute("SELECT secret FROM local_key WHERE id=1").fetchone()[0]
            filters = {"route": route, "pattern": pattern, "role": role, "metric": metric}
            if metric_name:
                filters["metric_key"] = _digest(key, metric_name.lower())
            if environment:
                filters["environment_key"] = _digest(key, environment)
            entries = []
            for rev, identity, data in db.execute("""
                SELECT rev,topic,summary FROM revisions WHERE rev IN (SELECT MAX(rev) FROM revisions GROUP BY topic)
            """):
                item = dict(json.loads(data), id=identity, revision=rev)
                if all(expected is None or item[k] == expected for k, expected in filters.items()):
                    entries.append(item)
            return sorted(entries, key=lambda item: (_STATES.index(item["status"]), -item["positive_models"],
                                                     item["id"]))

    def suggest(self, profile, *, route, metric, metric_name, environment, capabilities=None):
        """Suggest local drafts only for exact measurement context on matching structures."""
        for value, name in ((route, "route"), (metric, "metric"), (metric_name, "metric_name"),
                            (environment, "environment")):
            _identity(value, name)
        entries = self.search(route=route, metric=metric, metric_name=metric_name, environment=environment)
        drafts = []
        seen = set()
        for entry in entries:
            if entry["status"] != "recommended":
                continue
            draft = make_draft(entry)
            result = match_recipes(profile, route, [draft], capabilities=capabilities)[0]
            if result["state"] == "matched" and draft["id"] not in seen:
                seen.add(draft["id"])
                drafts.append(draft)
        return drafts

    def show(self, identity):
        if self.mode == "isolated" or not self.db_path.exists():
            raise ValueError("Unknown entry")
        with closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return _head(db, identity)

    def history(self, identity):
        """List revision IDs and parent links without exposing the experiment journal."""
        if self.mode == "isolated" or not self.db_path.exists():
            return []
        with closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return [dict(revision=rev, parent=parent, status=json.loads(data)["status"], created_at=stamp)
                    for rev, parent, data, stamp in db.execute("""
                        SELECT rev,parent,summary,created_at FROM revisions WHERE topic=? ORDER BY rev DESC
                    """, (identity,))]

    def rollback(self, identity, revision, *, expected_revision=None):
        """Branch from a prior local revision without erasing evidence."""
        if type(revision) is not int or revision <= 0:
            raise ValueError("A positive revision number is required")
        with closing(self._writer()) as db, db:
            head = _head(db, identity)
            if expected_revision is not None and expected_revision != head["revision"]:
                raise ValueError("Stale recommendation revision")
            target = _head(db, identity, revision)
            return _revise(db, self.root, identity, _json(_topic_fields(target)), revision, None)

    def export(self, identity, destination):
        """Write a portable, unverified draft locally. Never send contributions."""
        if self.mode != "shared_local" or self.readonly:
            raise ValueError("Sharing disabled by knowledge policy")
        entry = self.show(identity)
        data = {k: entry[k] for k in ("positive_models", "negative_models", "conflicts", "ties", "invalid")}
        files = _draft_files(entry)
        files["evidence.json"] = json.dumps(data, indent=2) + "\n"
        path = Path(destination)
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, content in files.items():
            (path / name).write_text(content, encoding="utf-8")
        return {"state": "draft", "files": sorted(files)}


def _topic_fields(entry):
    return {k: entry[k] for k in ("route", "pattern", "role", "previous", "use", "metric", "direction",
                                  "metric_key", "metric_name", "environment_key", "tolerance_key")}
