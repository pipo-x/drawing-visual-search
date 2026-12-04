"""Drawing visual search, server: a small local web app. Open http://127.0.0.1:8860/ after starting it with run.sh.

LOCAL ONLY. It listens on 127.0.0.1, refuses any request whose Host or Origin is not this address (so a web page in
your browser cannot use it to read files), makes no network call unless the rented-GPU search is switched on (engine.py,
"WHERE"), and keeps everything under work/ next to this file
(rendered plan pages, uploaded copies, search results, exports). Delete that folder to remove every trace of the plans
opened. It can list and read any file you point it at: that is its job.
Flow: add sheets (/api/open, one call per page) -> box the pick in the browser -> /api/search over every sheet (SAM 3,
engine.py) -> the boxes are compared with the pick and grouped (review.py) -> the person keeps or removes them
(/api/decisions) -> the marked-up sheets and the counts are written by /api/export_takeoff (/api/export and /plot/...
write the same search as plain kept / removed boxes).
API (JSON unless said): GET /api/ls?dir=  /api/weights  /api/pdfinfo?path=  /api/job?id=&since=  /api/review?id=
  GET/POST /api/project (the takeoff in progress)   POST /api/export_takeoff {sheets, items}
  POST /api/open {path, page}  /api/upload?name= (raw bytes)  /api/estimate  /api/search  /api/cancel {id}
       /api/decisions {id, dec}  /api/export {id, dec, sheets}  /api/reveal {id}  /api/warm
  pictures: /img/<sheet>.png  /thumb/<sheet>.jpg  /atlas/<search>.png  /plot/<search>/<sheet index>.jpg?max=  /crop/<search>/<item>.jpg
  /export/<search>/<file>
Does not check: the answers (there is no key); the person looks at the boxes.
"""

import json
import re
import subprocess
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402
import review as RV  # noqa: E402

PORT = 8860
OK_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
INDEX = Path(__file__).resolve().parent / "index.html"
JID = r"[0-9a-f]{10}"
TYPES = {".pdf": "application/pdf", ".csv": "text/csv; charset=utf-8", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png"}


def job_file(jid):
    f = E.WORK / "jobs" / f"{jid}.json"
    if not re.fullmatch(JID, jid) or not f.exists():
        raise ValueError("unknown search")
    return json.loads(f.read_text())


def jpeg(img, q=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise ValueError("could not make the picture")
    return buf.tobytes()


class H(BaseHTTPRequestHandler):
    server_version = "finder"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", cache=False):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _guard(self):
        if self.headers.get("Host", "") not in OK_HOSTS:
            self._send(403, {"error": "this server answers only on 127.0.0.1"})
            return False
        o = self.headers.get("Origin")
        if o and o not in {f"http://{h}" for h in OK_HOSTS}:
            self._send(403, {"error": "request from another site refused"})
            return False
        return True

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if not self._guard():
            return
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            m = re.fullmatch(r"/(img|thumb)/([0-9a-f]{12})\.(png|jpg)", u.path)
            if m:
                f = E.WORK / "sheets" / (f"{m.group(2)}.png" if m.group(1) == "img" else f"{m.group(2)}_t.jpg")
                return self._send(200, f.read_bytes(), "image/png" if m.group(1) == "img" else "image/jpeg", cache=True) if f.exists() else self._send(404, {"error": "no such sheet"})
            m = re.fullmatch(rf"/atlas/({JID})\.png", u.path)
            if m:
                f = E.WORK / "jobs" / f"{m.group(1)}_atlas.png"
                return self._send(200, f.read_bytes(), "image/png") if f.exists() else self._send(404, {"error": "no such search"})
            m = re.fullmatch(rf"/plot/({JID})/(\d+)\.jpg", u.path)
            if m:
                jid, s = m.group(1), int(m.group(2))
                job, rev = job_file(jid), RV.load(E, jid)
                dec = RV.decisions(E, jid, rev)
                ids = [i for i, it in enumerate(rev["items"]) if it[0] == s]
                img = RV.plot(E, job["targets"][s], [rev["items"][i][1:5] for i in ids], [dec[i] for i in ids],
                              max_side=min(int(q.get("max", 1800)), 7000), removed=q.get("removed", "1") == "1")
                return self._send(200, jpeg(img), "image/jpeg")
            m = re.fullmatch(rf"/crop/({JID})/(\d+)\.jpg", u.path)
            if m:
                jid, i = m.group(1), int(m.group(2))
                job, rev = job_file(jid), RV.load(E, jid)
                it = rev["items"][i]
                sid = job["targets"][it[0]]
                m = E.sheet_meta(sid)
                f = 1.0 if max(m["w"], m["h"]) <= 5000 or max(it[3] - it[1], it[4] - it[2]) < 60 else 0.5   # big sheets: half size is enough for a look
                img = E.gray(sid, f)
                b = [v * f for v in it[1:5]]
                side = max(b[2] - b[0], b[3] - b[1]) * 4.5
                out = cv2.cvtColor(RV.thumb(img, b, size=300, ctx=4.5), cv2.COLOR_GRAY2BGR)
                k = 300 / max(side, 1)
                w, h = (b[2] - b[0]) * k, (b[3] - b[1]) * k
                cv2.rectangle(out, (int(150 - w / 2) - 3, int(150 - h / 2) - 3), (int(150 + w / 2) + 3, int(150 + h / 2) + 3), (214, 80, 98), 2, cv2.LINE_AA)
                return self._send(200, jpeg(out), "image/jpeg", cache=True)
            m = re.fullmatch(rf"/export/({JID})/([A-Za-z0-9._-]+)", u.path)
            if m:
                f = E.WORK / "exports" / m.group(1) / m.group(2)
                if not f.is_file() or f.suffix not in TYPES:
                    return self._send(404, {"error": "no such file"})
                return self._send(200, f.read_bytes(), TYPES[f.suffix])
            if u.path == "/api/ls":
                d = Path(q.get("dir") or Path.home()).expanduser()
                if not d.is_dir():
                    return self._send(400, {"error": "not a folder"})
                dirs, files = [], []
                for p in sorted(d.iterdir(), key=lambda x: x.name.lower()):
                    if p.name.startswith("."):
                        continue
                    try:
                        if p.is_dir():
                            dirs.append(p.name)
                        elif p.suffix.lower() == ".pdf" or p.suffix.lower() in E.IMG_EXT:
                            files.append({"name": p.name, "mb": round(p.stat().st_size / 1e6, 1)})
                    except OSError:
                        continue
                return self._send(200, {"dir": str(d.resolve()), "parent": str(d.resolve().parent), "dirs": dirs, "files": files})
            if u.path == "/api/pdfinfo":
                p = Path(unquote(q.get("path", ""))).expanduser()
                if not p.is_file():
                    return self._send(400, {"error": "no such file"})
                return self._send(200, {"pages": E.pdf_info(p)[0] if p.suffix.lower() == ".pdf" else 1})
            if u.path == "/api/project":                       # the takeoff in progress: sheets, items, settings (one file)
                f = E.WORK / "project.json"
                return self._send(200, json.loads(f.read_text()) if f.exists() else {})
            if u.path == "/api/weights":
                return self._send(200, [{"key": k, "name": v[0], "ok": v[1].exists()} for k, v in E.WEIGHTS.items()])
            if u.path == "/api/job":
                job = E.ENGINE.jobs.get(q.get("id", ""))
                return self._send(200, job.view(int(q.get("since", 0)))) if job else self._send(404, {"error": "unknown search"})
            if u.path == "/api/review":
                jid = q.get("id", "")
                job_file(jid)
                rev = RV.load(E, jid)
                rev["dec"] = RV.decisions(E, jid, rev)
                return self._send(200, rev)
            return self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            return self._send(400, {"error": str(e)[:300]})

    def do_POST(self):
        if not self._guard():
            return
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/upload":
                n = int(self.headers.get("Content-Length") or 0)
                name = re.sub(r"[^A-Za-z0-9._-]", "_", q.get("name", "plan"))[:80]
                dst = E.WORK / "uploads" / f"{E._sid(name, n)}_{name}"
                dst.write_bytes(self.rfile.read(n))
                return self._send(200, {"path": str(dst)})
            body = self._json_body()
            if u.path == "/api/open":
                return self._send(200, E.open_sheet(body["path"], int(body.get("page", 1))))
            if u.path == "/api/estimate":
                return self._send(200, E.estimate(body))
            if u.path == "/api/search":
                job = E.ENGINE.start(body)
                return self._send(200, {"id": job.id})
            if u.path == "/api/cancel":
                job = E.ENGINE.jobs.get(body.get("id", ""))
                if job:
                    job.cancel = True
                    if job.proc and job.proc.poll() is None:
                        job.proc.kill()                        # a rented-GPU search: stop waiting for the GPUs
                return self._send(200, {"ok": True})
            if u.path == "/api/warm":                          # start a rented GPU ahead of a search (does nothing when not set up)
                E.ENGINE.warm()
                return self._send(200, {"ok": True})
            if u.path == "/api/decisions":
                rev = RV.load(E, body["id"]) if re.fullmatch(JID, body.get("id", "")) else None
                if rev is None or len(body["dec"]) != rev["n"]:
                    return self._send(400, {"error": "the judgements do not match this search"})
                RV.save_decisions(E, body["id"], rev, [int(v) for v in body["dec"]])
                return self._send(200, {"ok": True})
            if u.path == "/api/export":
                job = job_file(body["id"])
                rev = RV.load(E, body["id"])
                if len(body["dec"]) != rev["n"]:
                    return self._send(400, {"error": "the judgements do not match this search"})
                metas = [E.sheet_meta(sid) for sid in job["targets"]]
                return self._send(200, RV.export(E, body["id"], job["targets"], metas, [int(v) for v in body["dec"]]))
            if u.path == "/api/project":
                E.put(E.WORK / "project.json", json.dumps(body))
                return self._send(200, {"ok": True})
            if u.path == "/api/export_takeoff":
                sheets = [str(x) for x in body["sheets"]]
                metas = [E.sheet_meta(sid) for sid in sheets]
                items = [{"name": str(it["name"])[:80], "color": [int(v) for v in it["color"]][:3],
                          "marks": [[int(m[0])] + [float(v) for v in m[1:5]] + [str(m[5]) if len(m) > 5 else "found"] for m in it["marks"] if 0 <= int(m[0]) < len(sheets)]}
                         for it in body["items"]]
                import hashlib
                import time
                return self._send(200, RV.export_takeoff(E, hashlib.sha1(str(time.time()).encode()).hexdigest()[:10], sheets, metas, items))
            if u.path == "/api/reveal":
                d = E.WORK / "exports" / body.get("id", "")
                if not re.fullmatch(JID, body.get("id", "")) or not d.is_dir():
                    return self._send(400, {"error": "nothing was exported for this search"})
                subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(d)], timeout=20)   # show the folder
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            return self._send(400, {"error": str(e)[:300]})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"drawing visual search on http://127.0.0.1:{PORT}/  (local only)", flush=True)
    srv.serve_forever()
