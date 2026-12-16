"""Shared I/O for detectors: load pool rows (optionally NormGuard-defended) and cache scores by uid.

Scores are stored with the convention  higher score => more likely machine / watermarked.
  outputs/scores/<gen_tag>/<dataset>__<detector>__<defense>.jsonl   {uid, score}
"""
import json

from src.utils import DATA, OUTPUTS, read_jsonl, repair_jsonl_tail


def load_rows(gen_tag, ds, splits=("dev", "test"), defense="none", where=None):
    rows = [r for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl") if r["split"] in splits]
    if where is not None:
        rows = [r for r in rows if where(r)]
    if defense != "none":
        defended = {r["uid"]: r["text"] for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}__{defense}.jsonl")}
        missing = [r["uid"] for r in rows if r["uid"] not in defended]
        if missing:
            raise RuntimeError(f"{len(missing)} rows have no '{defense}' text; run src.defenses.apply first")
        rows = [dict(r, text=defended[r["uid"]]) for r in rows]
    return rows


def load_ood_rows(name, defense="none"):
    """External test sets (data/processed/ood_*.jsonl); uid = id, no attacks."""
    rows = [dict(r, uid=r["id"], attack="none", watermark="none") for r in read_jsonl(DATA / "processed" / f"{name}.jsonl")]
    if defense != "none":
        defended = {r["uid"]: r["text"] for r in read_jsonl(DATA / "processed" / f"{name}__{defense}.jsonl")}
        rows = [dict(r, text=defended.get(r["uid"], r["text"])) for r in rows]
    return rows


def score_path(gen_tag, ds, detector, defense="none"):
    return OUTPUTS / "scores" / gen_tag / f"{ds}__{detector}__{defense}.jsonl"


def load_scores(gen_tag, ds, detector, defense="none"):
    path = score_path(gen_tag, ds, detector, defense)
    return {r["uid"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}


class ScoreWriter:
    """Append-only writer that skips uids already scored (makes long runs resumable).

    For a defended run, texts the defense left unchanged reuse the undefended score instead of being rescored.
    """

    def __init__(self, gen_tag, ds, detector, defense="none"):
        self.path = score_path(gen_tag, ds, detector, defense)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        repair_jsonl_tail(self.path)
        self.done = set(load_scores(gen_tag, ds, detector, defense))
        self.f = open(self.path, "a", encoding="utf-8")
        self.reuse = {}
        if defense != "none" and not gen_tag.startswith("ood"):
            base = load_scores(gen_tag, ds, detector, "none")
            if base:
                orig = {r["uid"]: r["text"] for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")}
                self.reuse = {uid: (orig.get(uid), s) for uid, s in base.items()}

    def todo(self, rows):
        out = []
        for r in rows:
            if r["uid"] in self.done:
                continue
            orig_text, s = self.reuse.get(r["uid"], (None, None))
            if orig_text is not None and orig_text == r["text"]:
                self.write(r["uid"], s)
            else:
                out.append(r)
        self.f.flush()
        return out

    def write(self, uid, score, **extra):
        self.f.write(json.dumps(dict(uid=uid, score=float(score), **extra), ensure_ascii=False) + "\n")
        self.done.add(uid)

    def close(self):
        self.f.close()
