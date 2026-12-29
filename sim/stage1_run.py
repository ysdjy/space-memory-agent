# -*- coding: utf-8 -*-
"""阶段一测试:四台监控相机(各自定时轮转预置朝向),每 2 秒一拍。先盘点,再按剧本改场景,看智能体记的和报的对不对。"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "sim"))
import cams, scenario
from site_hall import SITE
from sma.llm import LLM
from sma.features import Features
from sma.agent import SpaceAgent
from sma.fixed import FixedWatcher
OUT = R / "out/s1"; FR = OUT / "frames"; TICK = 2.0; DWELL = 3; N = int(sys.argv[1]) if len(sys.argv) > 1 else 62
llm = LLM(); ag = SpaceAgent(SITE, llm); fw = FixedWatcher(ag.mem, llm, Features())
for c, i in cams.VIEWS: fw.add_view(cams.vid(c, i), c, cams.cam(c, i))
rng = np.random.default_rng(0); log = []
def frame(k, v):
    im = cv2.imread(str(FR / f"{k}_{v}.jpg"))[..., ::-1].astype(np.int16); return np.clip(im + rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8)      # 加一点传感器噪点
def score(k, tag):
    truth = {n: p for n, p in scenario.state(k).items() if p[2] > -1}; ents = ag.mem.present(); used = set(); rows = []
    for n, p in truth.items():
        c = [(float(np.hypot(e.xyz[0] - p[0], e.xyz[1] - p[1])), e) for e in ents if e.id not in used]; d, e = min(c, key=lambda x: x[0], default=(9, None))
        if e is not None and d < 1.5: used.add(e.id); rows.append((scenario.CN[n], e.name, d, e.conf, sorted(e.sources)))
        else: rows.append((scenario.CN[n], None, None, 0, []))
    extra = [e for e in ents if e.id not in used]; hit = [r for r in rows if r[1]]
    print(f"\n== {tag}: 真实 {len(truth)} 件,记住 {len(hit)} 件,平均位置差 {100 * np.mean([r[2] for r in hit]) if hit else 0:.0f} cm,另外多记 {len(extra)} 项")
    for r in rows: print("   ", r[0], "→", r[1], "" if r[2] is None else f"差 {100 * r[2]:.0f} cm 可信 {r[3]:.2f} {r[4]}")
    for e in extra: print("    多记:", e.name, [round(float(v), 1) for v in e.xyz[:2]], sorted(e.sources), f"可信 {e.conf:.2f}")
    return {"tag": tag, "n": len(truth), "hit": len(hit), "err": float(np.mean([r[2] for r in hit])) if hit else None, "rows": rows, "extra": [(e.name, e.xyz[:2].tolist()) for e in extra]}
res = []; k = 0; t0 = time.time()
for tick in range(N):
    t = tick * TICK
    while k + 1 < len(scenario.S1) and tick >= scenario.S1[k + 1][0]:
        if k == 0: res.append(score(0, "盘点完"))
        k += 1; print(f"\n>>> t={t:.0f}s 现场变化:{scenario.S1[k][1]}"); log.append({"t": t, "truth": scenario.S1[k][1]})
    for c in cams.CAMS:
        i = (tick // DWELL) % len(cams.CAMS[c]["look"]); v = cams.vid(c, i)
        for ev in fw.tick(v, frame(k, v), t):
            if ev["kind"] != "登记": print(f"    [{t:.0f}s {v}] {ev['text']}")
            log.append(ev)
res.append(score(k, "结束时"))
st = fw.stats; print(f"\n每拍比画面 {np.median(st['tick_ms']):.0f} ms(中位);大模型共 {llm.calls} 次、{llm.seconds:.0f} s,其中判断变化 {st['llm_n']} 次、每次 {np.mean(st['llm_s']) if st['llm_s'] else 0:.1f} s;总用时 {time.time() - t0:.0f} s")
for q in ("灭火器现在在哪?", "纸箱在哪里?", "今天现场有什么变化?", "空压机在哪个位置?", "叉车在哪?"):
    a = ag.ask(q, N * TICK); print("问:", q, "\n答:", a.strip()); log.append({"q": q, "a": a})
ag.mem.save(OUT / "memory.json"); json.dump({"log": log, "res": res, "llm": llm.log}, open(OUT / "run.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
