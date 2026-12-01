"""How much does each lightweight choice cost? Small model vs bigger model, on the same data.

  text   : re-embed the real-file index's chunks with each embedding model and score the real questions
           (Hit@1 / MRR@10, semantic and hybrid), plus model size on disk, load RAM, and ms per chunk.
  ocr    : PP-OCRv5 mobile vs server recognizer on text images from the synthetic corpus (token recall, s/image).

    RECALL_HOME=~/.recall_real python eval/lightweight_eval.py text --models BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5 BAAI/bge-large-en-v1.5
    python eval/lightweight_eval.py ocr --corpus eval/data --n 40
"""
import argparse
import csv
import json
import re
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recall import config, index  # noqa: E402
from recall.search import Filters, Searcher  # noqa: E402


def rss_mb():
    return int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) // 1024


def dir_mb(name):
    slug = name.split("/")[-1].lower()
    total = 0
    for d in config.EMBED_CACHE.iterdir():
        if slug in d.name.lower():
            total += sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and not f.is_symlink())
            total += sum(f.resolve().stat().st_size for f in d.rglob("*") if f.is_symlink() and f.suffix == ".onnx")
    return total / 1e6


def text_eval(models):
    from fastembed import TextEmbedding

    con = index.connect()
    s = Searcher(con)
    rows = con.execute("SELECT c.id, c.file_id, c.text, f.name, f.path FROM chunks c JOIN files f ON f.id = c.file_id "
                       "WHERE f.status='ok' AND f.duplicate_of IS NULL").fetchall()
    fids = np.array([r["file_id"] for r in rows])
    names = {r["file_id"]: r["name"] for r in rows}
    passages = [f"{Path(r['path']).stem}\n{r['text']}" for r in rows]
    qs = [q for q in csv.DictReader(open(ROOT / "real_test" / "test_questions.csv", encoding="utf-8-sig"))
          if "photo" not in q["type"].lower() and "expected to fail" not in q["type"].lower()]
    allowed = s._allowed_files(Filters())
    out = []
    for m in models:
        r0 = rss_mb()
        t = time.perf_counter()
        model = TextEmbedding(m, cache_dir=str(config.EMBED_CACHE))
        load_s = time.perf_counter() - t
        t = time.perf_counter()
        P = np.array(list(model.passage_embed(passages, batch_size=8)), dtype=np.float32)
        ms_chunk = (time.perf_counter() - t) * 1000 / len(passages)
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        ram = rss_mb() - r0
        res = {"semantic": [], "hybrid": []}
        t = time.perf_counter()
        for q in qs:
            qv = np.array(list(model.query_embed([q["question"]])), dtype=np.float32)[0]
            qv /= np.linalg.norm(qv)
            sims = P @ qv
            sem = {}
            for i in np.argsort(-sims):
                f = int(fids[i])
                if f not in sem:
                    sem[f] = float(sims[i])
            kw = s._keyword(q["question"], allowed)
            floor = min(sem.values())
            kmax = max((v for v, _ in kw.values()), default=0.0) or 1.0
            hyb = {f: sem.get(f, floor) + s.kw_weight * kw.get(f, (0.0,))[0] / kmax for f in set(sem) | set(kw)}
            for key, sc in (("semantic", sem), ("hybrid", hyb)):
                ranked = [names.get(f) for f in sorted(sc, key=lambda f: -sc[f])[:10]]
                res[key].append(ranked.index(q["correct_file"]) + 1 if q["correct_file"] in ranked else None)
        q_ms = (time.perf_counter() - t) * 1000 / len(qs)
        row = {"model": m, "disk_MB": round(dir_mb(model.model_name), 1), "load_s": round(load_s, 1), "RAM_MB": ram,
               "ms_per_chunk": round(ms_chunk, 1), "ms_per_query": round(q_ms, 1), "questions": len(qs)}
        for key, ranks in res.items():
            row[f"{key}_hit1"] = round(sum(r == 1 for r in ranks) / len(ranks), 3)
            row[f"{key}_mrr"] = round(statistics.mean(1 / r if r else 0 for r in ranks), 3)
        print(json.dumps(row), flush=True)
        out.append(row)
        del model, P
    return out


def ocr_eval(corpus, n):
    from PIL import Image
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    from recall import extract

    man = json.loads((Path(corpus) / "manifest.json").read_text())["files"]
    items = [(k, v) for k, v in sorted(man.items()) if v["style"] != "photo" and not v["pdf"] and not v.get("duplicate_of")][:n]
    toks = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    out = []
    for mt in (ModelType.MOBILE, ModelType.SERVER):
        r0 = rss_mb()
        # PP-OCRv5 ships its big "server" recognizer only as the Chinese+English model, so that is the comparison.
        lang = LangRec.EN if mt == ModelType.MOBILE else LangRec.CH
        extract._ocr = RapidOCR(params={"Rec.lang_type": lang, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": mt,
                                        "Global.use_cls": False, "Global.log_level": "error"})
        rec, ok, secs = [], 0, []
        for name, v in items:
            with Image.open(Path(corpus) / "files" / name) as im:
                t = time.perf_counter()
                got = set(toks(extract.ocr_image(im)))
                secs.append(time.perf_counter() - t)
            truth = toks(v["text"])
            tr = sum(t in got for t in truth) / max(1, len(truth))
            rec.append(tr)
            ok += tr >= 0.9
        row = {"ocr_rec_model": f"{mt.value} ({lang.value})", "images": len(items), "token_recall": round(statistics.mean(rec), 3),
               "success_rate": round(ok / len(items), 3), "s_per_image": round(statistics.mean(secs[1:]), 2),
               "RAM_MB": rss_mb() - r0}
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["text", "ocr"])
    ap.add_argument("--models", nargs="+", default=["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"])
    ap.add_argument("--corpus", default=str(ROOT / "eval" / "data"))
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    rows = text_eval(a.models) if a.what == "text" else ocr_eval(a.corpus, a.n)
    (ROOT / "eval" / "results").mkdir(exist_ok=True)
    (ROOT / "eval" / "results" / f"lightweight_{a.what}.json").write_text(json.dumps(rows, indent=1))
