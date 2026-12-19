"""Shared I/O for detectors: load pool rows (optionally NormGuard-defended) and cache scores by uid.

Scores are stored with the convention  higher score => more likely machine / watermarked.
  outputs/scores/<gen_tag>/<dataset>__<detector>__<defense>.jsonl   {uid, score}
"""

import json

from src.utils import DATA, OUTPUTS, read_jsonl, repair_jsonl_tail


def load_rows(gen_tag, ds, splits=("dev", "test"), defense="none", where=None):
    rows = [
        r
        for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")
        if r["split"] in splits
    ]
    if where is not None:
        rows = [r for r in rows if where(r)]
    if defense != "none":
        defended = {
            r["uid"]: r["text"]
            for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}__{defense}.jsonl")
        }
        missing = [r["uid"] for r in rows if r["uid"] not in defended]
        if missing:
            raise RuntimeError(
                f"{len(missing)} rows have no '{defense}' text; run src.defenses.apply first"
            )
        rows = [dict(r, text=defended[r["uid"]]) for r in rows]
    return rows


def load_ood_rows(name, defense="none"):
    """External test sets (data/processed/ood_*.jsonl); uid = id, no attacks."""
    rows = [
        dict(r, uid=r["id"], attack="none", watermark="none")
        for r in read_jsonl(DATA / "processed" / f"{name}.jsonl")
    ]
    if defense != "none":
        defended = {
            r["uid"]: r["text"]
            for r in read_jsonl(DATA / "processed" / f"{name}__{defense}.jsonl")
        }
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
                orig = {
                    r["uid"]: r["text"]
                    for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")
                }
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
        self.f.write(
            json.dumps(dict(uid=uid, score=float(score), **extra), ensure_ascii=False)
            + "\n"
        )
        self.done.add(uid)

    def close(self):
        self.f.close()


def cross_generator_scores(gen_tag, ds, detector, defense="none"):
    """{(uid, text): score} from OTHER generators' score files, for generator-independent detectors only
    (zero-shot detectors score a text with fixed observer/performer models, so a text scores the same
    whichever generator's pool it sits in). Covers human rows (same uid and text in every pool, including
    their rule-based attacks) and the OOD sets. Matching on the text as well as the uid means a text that
    differs (e.g. another generator's paraphrase of a human text) is always rescored."""
    ood = gen_tag.startswith("ood_")
    out = {}
    root = OUTPUTS / "scores"
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name == gen_tag or d.name.startswith("ood_") != ood:
            continue
        scores = load_scores(d.name, ds, detector, defense)
        if not scores:
            continue
        if ood:
            texts = {r["uid"]: r["text"] for r in load_ood_rows(ds, defense)}
        else:
            other = d.name
            src = DATA / "attacked" / other / f"{ds}.jsonl"
            if not src.exists():
                continue
            human = {r["uid"]: r for r in read_jsonl(src) if r["generator"] == "human"}
            if defense != "none":
                dpath = DATA / "attacked" / other / f"{ds}__{defense}.jsonl"
                if not dpath.exists():
                    continue
                texts = {
                    r["uid"]: r["text"] for r in read_jsonl(dpath) if r["uid"] in human
                }
            else:
                texts = {u: r["text"] for u, r in human.items()}
        for uid, s in scores.items():
            t = texts.get(uid)
            if t is not None:
                out.setdefault((uid, t), s)
    return out
