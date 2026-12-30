# -*- coding: utf-8 -*-
"""在线演示的服务:回放三段实测记录 + 现场问答(把回放到的那一刻的记忆交给大模型回答)。
用法:python web/server.py [端口]      进门要口令(读小巡 local.yaml 里的访客口令,不抄进本工程)。"""
import hashlib, hmac, json, os, secrets, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import yaml
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from sma.llm import LLM
from sma.agent import answer
from sma.memory import SpatialMemory
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8690; WEB = R / "web"; DATA = R / "out/demo"
_cfg = yaml.safe_load((R / "config.yaml").read_text(encoding="utf-8")); _src = yaml.safe_load(Path(_cfg["llm"]["from_file"]).expanduser().read_text(encoding="utf-8"))
def _guest():
    for f in (_cfg.get("web") or {}).get("password_from", []):                 # 访客口令沿用小巡对外演示的那一个(运行时去读,不抄进本工程)
        try:
            pw = (yaml.safe_load(Path(f).expanduser().read_text(encoding="utf-8")).get("guest") or {}).get("password")
            if pw: return str(pw)
        except Exception: pass
    return ""
PW = str(os.environ.get("SMA_PASSWORD") or _guest())
if not PW: PW = secrets.token_urlsafe(6); print("没找到访客口令,临时生成了一个:", PW, flush=True)
KEY = secrets.token_bytes(16); TOKEN = hmac.new(KEY, PW.encode(), hashlib.sha256).hexdigest()[:32]
llm = LLM(); busy = threading.Semaphore(2); cache = {}; fails = {}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".css": "text/css"}
LOGIN = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>空间记忆智能体</title>
<body style="margin:0;background:#fff;color:#243240;font:16px/1.6 system-ui,'PingFang SC','Microsoft YaHei',sans-serif;display:grid;place-items:center;min-height:100vh">
<form method=post action=login style="width:min(340px,86vw);background:#fff;padding:26px;border-radius:8px;border:1px solid #e1e6eb"><h1 style="font-size:22px;margin:0 0 6px">空间记忆智能体</h1><p style="color:#7a8794;margin:0 0 18px">在线演示 · 请输入访问口令</p>
<input name=pw type=password autofocus placeholder="口令" style="width:100%;box-sizing:border-box;padding:11px 12px;border-radius:6px;border:1px solid #e1e6eb;background:#fff;color:#243240;font-size:16px">
<button style="margin-top:12px;width:100%;padding:11px;border:0;border-radius:6px;background:#2b8fd6;color:#fff;font-size:16px">进入</button>__MSG__</form>"""
def data(n):
    f = DATA / f"s{n}/data.json"; m = f.stat().st_mtime
    if cache.get(n, (0,))[0] != m: cache[n] = (m, json.loads(f.read_text(encoding="utf-8")))
    return cache[n][1]
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, body, ct="text/plain; charset=utf-8", extra=()):
        b = body if isinstance(body, bytes) else body.encode(); self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b)))
        for k, v in extra: self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)
    def authed(self): return os.environ.get("SMA_OPEN") == "1" or any(c.strip() == f"sma={TOKEN}" for c in (self.headers.get("Cookie") or "").split(";"))
    def do_GET(self):
        p = urlparse(self.path).path
        if not self.authed(): return self.send(200, LOGIN.replace("__MSG__", ""), TYPES[".html"]) if p in ("/", "/index.html") else self.send(401, "需要口令")
        if p == "/": p = "/index.html"
        f = (DATA / p[6:]) if p.startswith("/data/") else (WEB / p[1:]); f = f.resolve()
        if not (str(f).startswith(str(DATA.resolve())) or str(f).startswith(str(WEB.resolve()))) or not f.is_file() or f.suffix not in TYPES: return self.send(404, "没有这个文件")
        self.send(200, f.read_bytes(), TYPES[f.suffix], [("Cache-Control", "no-cache" if f.suffix in (".html", ".json") else "max-age=3600")])
    def do_POST(self):
        p = urlparse(self.path).path; body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 20000))
        if p.endswith("/login"):
            ip = self.headers.get("Cf-Connecting-Ip") or self.client_address[0]; n, t = fails.get(ip, (0, 0))
            if n >= 8 and time.time() - t < 600: return self.send(429, "试的次数太多,10 分钟后再来")
            if hmac.compare_digest((parse_qs(body.decode()).get("pw") or [""])[0].strip(), PW): fails.pop(ip, None); return self.send(303, "", extra=[("Location", "./"), ("Set-Cookie", f"sma={TOKEN}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")])
            fails[ip] = (n + 1, time.time()); return self.send(200, LOGIN.replace("__MSG__", "<p style='color:#e5484d'>口令不对</p>"), TYPES[".html"])
        if not self.authed(): return self.send(401, "需要口令")
        if p == "/api/ask":
            try:
                r = json.loads(body); n = int(r["stage"]); T = float(r["t"]); q = str(r["q"]).strip()[:200]; d = data(n)
                if not q: return self.send(400, "空问题")
                snap = [s for s in d["snaps"] if s["t"] <= T]; ents = snap[-1]["ents"] if snap else []; evs = [e for e in d.get("stream", d["events"]) if e["t"] <= T]
                mem = SpatialMemory(d["site"]); blind = [] if n == 2 else [[*mem.where(b["xy"]), f"{b['area']:.0f}平方米"] for b in d["blind"]]
                if not busy.acquire(timeout=20): return self.send(503, "问的人太多,稍等再问")
                try: a = answer(llm, q, ents, evs, blind, T).strip()
                finally: busy.release()
                return self.send(200, json.dumps({"a": a}, ensure_ascii=False), TYPES[".json"])
            except Exception as e: return self.send(500, json.dumps({"err": f"{type(e).__name__}: {e}"[:200]}, ensure_ascii=False), TYPES[".json"])
        self.send(404, "")
if __name__ == "__main__":
    print(f"空间记忆智能体在线演示:http://127.0.0.1:{PORT}", flush=True); ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
