# -*- coding: utf-8 -*-
"""仿真现场:大厅 + 一只机器狗(Gazebo,真机条件:彩色相机 + 前向雷达 + 里程计)+ 四台监控相机(三维实时渲染)。
给智能体提供的只有传感器数据:狗的画面/距离图/狗自己估的位置;监控的画面。真值只用来打分。"""
import os, sys, time, math, json, shutil, threading, types
os.environ["XIAOXUN_MAP_SIZE"] = "80"; os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
import numpy as np
X = Path("/var/tmp/brainary_dog/xx_percept"); R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(X), str(X / "perception_kit"), str(R), str(R / "sim")]; HERE = os.getcwd(); os.chdir(X)
os.environ["XIAOXUN_SIM_ENV"] = str(Path.home() / "miniconda3/envs/xiaoxun")
import cv2
from xiaoxun.core import config as C
from xiaoxun.runtime.agent import Agent
from xiaoxun.runtime.body import GoTo, Settle
from xiaoxun.sim.robot import AS2W
from perception_kit.geometry import camera_from_frame
import cams, scenario
from live import LiveRender
class World:
    def __init__(self, out, layout, fixed=True):
        self.out = Path(out); shutil.rmtree(self.out, ignore_errors=True); self.out.mkdir(parents=True); shutil.rmtree("/dev/shm/sma_world", ignore_errors=True)
        cfg = C.load([], ["sim.scene=hall", "autonomy.own_will=false", "autonomy.keep_map=false", "autonomy.control=options", "chat.idle_s=0", "sim.cam_hz=10", "data_dir=/dev/shm/sma_world/data"]); cfg.setdefault("sim", {})["depth"] = "lidar"
        cfg["modules"]["perception"].setdefault("params", {}).update(expert="data/expert_hall.pt", proposer="geo")
        self.a = Agent(cfg, self.out / "xiaoxun"); self.dog = self.a.dog; self.put = dict(layout); self.a.body.call(lambda d: d.scene(set={k: list(v) for k, v in self.put.items()})); self.a.pause(1.0)
        self.speed = 0.45; self.show_dog = True; self.x0, self.y0, self.w0 = self.dog.spawn; self.rng = np.random.default_rng(0); self.path = []
        self.live = LiveRender((cams.W, cams.H), {k: list(v) for k, v in layout.items()}, AS2W.joint_names) if fixed else None
    def now(self): return float(self.a.body.state.t)
    def change(self, ch):
        self.put.update(ch); self.a.body.call(lambda d: d.scene(set={k: list(v) for k, v in ch.items()}))
    def own(self, x, y, yaw=0.0):
        c, s = math.cos(self.w0), math.sin(self.w0); dx, dy = x - self.x0, y - self.y0; return (c * dx + s * dy, -s * dx + c * dy, yaw - self.w0)
    def est(self):
        s = self.a.body.state; c, s_ = math.cos(self.w0), math.sin(self.w0); return np.array([self.x0 + c * s.x - s_ * s.y, self.y0 + s_ * s.x + c * s.y])
    def truth(self): return [float(v) for v in self.dog.truth[:2]]
    def dog_frame(self):
        """狗现在的一帧:画面、距离图(雷达点配出来的)、相机(场地坐标系,用狗自己估的位置)。"""
        f = self.a.body.photo("m"); s = f.state; c, s_ = math.cos(self.w0), math.sin(self.w0)
        st = types.SimpleNamespace(x=self.x0 + c * s.x - s_ * s.y, y=self.y0 + s_ * s.x + c * s.y, z=s.z, roll=s.roll, pitch=s.pitch, yaw=s.yaw + self.w0)
        return f.rgb, f.depth, camera_from_frame(types.SimpleNamespace(state=st, cam_pitch=f.cam_pitch, cam_xyz=f.cam_xyz, hfov=f.hfov, depth=f.depth)), float(f.stamp)
    def cam_frames(self, vids, with_dog=True):
        v = self.dog.viz; d = {"p": list(v["p"]), "rpy": list(v["rpy"]), "q": list(v["q"])} if (with_dog and self.show_dog and v) else {"p": [0, 0, -30], "rpy": [0, 0, 0], "q": [0.0] * len(AS2W.joint_names)}
        js = [{**d, "a": {}, "mov": {k: list(p) for k, p in self.put.items()}, "cam": [cams.CAMS[c]["p"], cams.CAMS[c]["look"][i]], "fov": cams.FOV} for c, i in vids]
        return [np.clip(im.astype(np.int16) + self.rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8) for im in self.live.shoot(js)]
    def go(self, x, y, hop=2.4, settle=False, face=None):
        """走到 (x, y):每段不超过 hop 米、面朝前进方向;只用狗自己估的位置。settle=True 时到了站稳;face=(x,y) 时到了转向那一点。"""
        cur = self.est(); g = np.array([x, y]); n = max(1, int(math.ceil(np.linalg.norm(g - cur) / hop))); ok = True
        for k in range(1, n + 1):
            p = cur + (g - cur) * k / n; h = math.atan2(g[1] - cur[1], g[0] - cur[0]); r, why = self.a.body.run_motion(GoTo(self.own(p[0], p[1], h), self.speed)); ok = ok and r
            if not r: print(f"    (这一段没走到:{why})", flush=True)
        if face is not None or settle:
            e = self.est(); h = math.atan2(face[1] - e[1], face[0] - e[0]) if face is not None else h; q = self.own(x, y, h); self.a.body.run_motion(GoTo(q, 0.5)); self.a.body.run_motion(Settle(q, 0.06, 0.05, 12, use_map=False)); self.a.pause(0.4)
        return ok
    def close(self):
        if self.live: self.live.close()
        sys.stdout.flush(); os._exit(0)
def sensing(w, mobile=None, fixed=None, lock=None, log=None, dt_m=0.7, dt_f=2.0, dwell=3, rec=None):
    """后台一直转:每 dt_m 秒(仿真时间)处理一帧狗的画面,每 dt_f 秒处理一拍监控(每台相机当前朝向那一个视角)。返回 (停止函数, 统计)。"""
    run = [True]; st = {"m_lag": [], "f_lag": [], "m_n": 0, "f_n": 0, "f_period": []}; lock = lock or threading.Lock()
    def emit(evs, src):
        for e in evs:
            if e["kind"] != "登记" or src == "狗" or True: print(f"    [{e['t']:.0f}s {src}] {e['text']}", flush=True)
            if log is not None: log.append(e)
            if rec is not None: rec.stream.append(dict(e))
    def loop():
        tm = tf = -1e9; tick = 0
        while run[0] and not w.a.body.dead:
            t = w.now()
            if mobile is not None and t - tm >= dt_m:
                tm = t; t0 = time.time()
                try:
                    rgb, depth, cam, ts = w.dog_frame()
                    with lock:
                        emit(mobile.frame(rgb, depth, cam, ts), "狗")
                        if rec: rec.dog_frame(ts, rgb, depth, cam, mobile.overlay, w.truth())
                    w.path.append((ts, *cam.center[:2])); st["m_n"] += 1; st["m_lag"].append(time.time() - t0)
                except Exception as e: print("    (狗这一帧出错:", type(e).__name__, e, ")", flush=True)
            if fixed is not None and t - tf >= dt_f:
                st["f_period"].append(t - tf); tf = t; t0 = time.time(); vids = [(c, (tick // dwell) % len(cams.CAMS[c]["look"])) for c in cams.CAMS]; tick += 1
                try:
                    ims = w.cam_frames(vids)
                    for (c, i), im in zip(vids, ims):
                        look = fixed.look(cams.vid(c, i), im, "重新对号") if fixed.stale(cams.vid(c, i), t) else None      # 大模型看图放在锁外面,不耽误机器狗那一路
                        with lock:
                            if look is not None: fixed.reassign(cams.vid(c, i), im, look, t); print(f"    [{t:.0f}s {cams.vid(c, i)}] 机器狗纠正过这里的东西,相机重新对号", flush=True)
                            emit(fixed.tick(cams.vid(c, i), im, t), cams.vid(c, i))
                            if rec: rec.cam_tick(t, cams.vid(c, i), im, fixed.overlay(cams.vid(c, i)), fixed.devices(t))
                    st["f_n"] += 1; st["f_lag"].append(time.time() - t0)
                except Exception as e: print("    (监控这一拍出错:", type(e).__name__, e, ")", flush=True)
            time.sleep(0.02)
    th = threading.Thread(target=loop, daemon=True); th.start()
    def stop(): run[0] = False; th.join(30)
    return stop, st
def score(mem, put, tag, tol=1.2):
    truth = {n: p for n, p in put.items() if p[2] > -1}; ents = mem.present(); used = set(); got = {}
    for d, n, e in sorted(((float(np.hypot(e.xyz[0] - p[0], e.xyz[1] - p[1])), n, e) for n, p in truth.items() for e in ents), key=lambda x: x[0]):      # 先配最近的一对
        if d < tol and n not in got and e.id not in used: got[n] = (d, e); used.add(e.id)
    rows = [({"truth": scenario.CN[n], "name": got[n][1].name, "err": got[n][0], "conf": got[n][1].conf, "by": sorted(got[n][1].sources)} if n in got else {"truth": scenario.CN[n], "name": None}) for n in truth]
    extra = [e for e in ents if e.id not in used]; hit = [r for r in rows if r["name"]]
    print(f"\n== {tag}: 真实 {len(truth)} 件,记住 {len(hit)} 件,平均位置差 {100 * np.mean([r['err'] for r in hit]) if hit else 0:.0f} cm,另外还记了 {len(extra)} 项", flush=True)
    for r in rows: print("   ", r["truth"], "→", r["name"], "" if not r["name"] else f"差 {100 * r['err']:.0f} cm 可信 {r['conf']:.2f} {r['by']}", flush=True)
    for e in extra: print("    另记:", e.name, [round(float(v), 1) for v in e.xyz[:2]], sorted(e.sources), f"可信 {e.conf:.2f}", flush=True)
    return {"tag": tag, "n": len(truth), "hit": len(hit), "err": float(np.mean([r["err"] for r in hit])) if hit else None, "rows": rows, "extra": [{"name": e.name, "xy": e.xyz[:2].tolist(), "by": sorted(e.sources)} for e in extra]}
