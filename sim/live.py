# -*- coding: utf-8 -*-
"""常驻的三维渲染:监控相机的「实时画面」。shoot(帧列表) → {名字: 图(RGB)}。"""
import base64, json, os, shutil, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2, numpy as np
ROOT = Path("/var/tmp/brainary_dog/xx_percept"); VID = Path.home() / "xiaoxun_percept_video"
class LiveRender:
    def __init__(self, size, movables, joints):
        self.jobs = []; self.got = {}; self.cv = threading.Condition(); self.ready = threading.Event(); self.err = []; me = self
        html = (VID / "render_hall.html").read_bytes().replace(b"if (!q.length) break;", b"if (!q.length) { await new Promise(r => setTimeout(r, 40)); continue; }"); assert b"setTimeout(r, 40)" in html
        setup = {"size": size, "joints": joints, "movables": movables}
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def ok(self, b, ct):
                self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_GET(self):
                p, _, q = self.path.partition("?")
                if p == "/": return self.ok(html, "text/html")
                if p == "/setup": return self.ok(json.dumps(setup).encode(), "application/json")
                if p == "/jobs": i = int(q.split("=")[1]); return self.ok(json.dumps(me.jobs[i:i + 20]).encode(), "application/json")
                f = ROOT / ("xiaoxun/web" + p if p.startswith("/vendor/") else p[1:])
                if not f.is_file(): return self.send_error(404)
                self.ok(f.read_bytes(), {"js": "text/javascript", "json": "application/json"}.get(f.suffix[1:], "application/octet-stream"))
            def do_POST(self):
                b = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/log":
                    t = b.decode()
                    if t.startswith("ready"): me.ready.set()
                    if t.startswith("error"): me.err.append(t); print("[3D]", t, flush=True)
                else:
                    with me.cv: me.got[self.path.split("/")[-1]] = cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), 1)[..., ::-1]; me.cv.notify_all()
                self.ok(b"", "text/plain")
        self.s = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=self.s.serve_forever, daemon=True).start(); self.prof = tempfile.mkdtemp(dir="/dev/shm")
        self.c = subprocess.Popen(["google-chrome", "--headless=new", "--no-first-run", f"--user-data-dir={self.prof}", "--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--disable-vulkan-surface", "--disable-background-timer-throttling",
                                   f"--window-size={size[0]},{size[1]}", f"http://127.0.0.1:{self.s.server_port}/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"})
        if not self.ready.wait(120): raise RuntimeError("三维渲染没起来")
        self.n = 0; self.lock = threading.Lock()
    def shoot(self, frames, timeout=60):
        with self.lock:
            names = []
            for f in frames: self.n += 1; k = f"f{self.n}"; names.append(k); self.jobs.append({**f, "out": k})
            with self.cv:
                if not self.cv.wait_for(lambda: all(k in self.got for k in names), timeout): raise RuntimeError("渲染超时")
                return [self.got.pop(k) for k in names]
    def close(self):
        self.c.terminate(); self.c.wait(); self.s.shutdown(); shutil.rmtree(self.prof, ignore_errors=True)
