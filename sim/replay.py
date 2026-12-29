# -*- coding: utf-8 -*-
"""离线重放:把 demo_run 录下的原始传感器数据(tape)再喂给智能体一遍,不用开仿真。用来查问题、改完代码后快速验证。
用法:python sim/replay.py 阶段号 [--dbg x,y] [--until 秒]"""
import sys, json, pickle, argparse
from pathlib import Path
X = Path("/var/tmp/brainary_dog/xx_percept"); R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(X / "perception_kit"), str(R), str(R / "sim")]
import cv2, numpy as np
from perception_kit.geometry import Camera
import cams
from site_hall import SITE
from sma.llm import LLM
from sma.features import Features
from sma.agent import SpaceAgent
from sma.mobile import MobileWatcher
from sma.fixed import FixedWatcher
ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--dbg"); ap.add_argument("--until", type=float, default=1e9); a = ap.parse_args()
T = Path(f"/dev/shm/sma_tape/s{a.stage}"); idx = pickle.load(open(T / "idx.pkl", "rb")); llm = LLM(); ag = SpaceAgent(SITE, llm); F = Features(); dev = [None]
ag.mem.plan = (np.load(X / "assets/hall/occ.npy"), -12.2, -0.6, 0.05)
fw = FixedWatcher(ag.mem, llm, F, devices=lambda t: dev[0] or []); mw = MobileWatcher(ag.mem, llm, F)
for c, i in cams.VIEWS: fw.add_view(cams.vid(c, i), c, cams.cam(c, i))
if a.dbg: mw.dbg = [tuple(float(v) for v in q.split(",")) for q in a.dbg.split(";")]
for r in idx:
    if r.get("t", 0) > a.until: break
    if r["k"] == "mark": print(f"\n>>> [{r['t']:.0f}s {r['kind']}] {r['text'][:60]}", flush=True); continue
    if r["k"] == "cam" and (dev.__setitem__(0, r.get("dev")) or fw.stale(r["vid"], r["t"])): im_ = cv2.imread(str(T / "c" / f"{r['n']}.jpg"))[..., ::-1]; fw.reassign(r["vid"], im_, fw.look(r["vid"], im_, "重新对号"), r["t"]); print(f"    [{r['t']:.0f}s {r['vid']}] 重新对号", flush=True)
    if r["k"] == "cam": dev[0] = r.get("dev"); evs = fw.tick(r["vid"], cv2.imread(str(T / "c" / f"{r['n']}.jpg"))[..., ::-1], r["t"]); src = r["vid"]
    else:
        z = np.load(T / "d" / f"{r['n']}.npz"); depth = z["depth"].astype(np.float32); rgb = cv2.imread(str(T / "d" / f"{r['n']}.jpg"))[..., ::-1]
        evs = mw.frame(rgb, depth, Camera(z["K"], z["T"], depth.shape), r["t"]); src = "狗"
    for e in evs:
        if e["kind"] != "登记" or src == "狗": print(f"    [{e['t']:.0f}s {src}] {e['text']}", flush=True)
print("\n记忆:"); [print("   ", e["name"], e["xyz"][:2], e["state"], e["conf"], e["seen_by"]) for e in ag.mem.table()]; print(f"大模型 {llm.calls} 次 {llm.seconds:.0f} s")
