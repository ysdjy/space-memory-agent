# -*- coding: utf-8 -*-
"""演示视频合成:片头 → 第一章 静态(监控相机)→ 第二章 动态(机器狗)→ 第三章 动静共同维护 → 收尾。
素材全部来自 sim/demo_run.py 录下的三段实测记录(out/demo/sN + /dev/shm/sma_tape/sN),这里只做排版和快放,不改内容。
用法:bash video/run.sh 输出.mp4            全片
      bash video/run.sh 目录 --shots 12       每隔 12 秒抽一帧存成 png(检查用)"""
import sys, json, math, bisect, subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

R = Path(__file__).resolve().parents[1]; TAPE = Path("/dev/shm/sma_tape"); W, H, FPS = 1920, 1080, 25
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"; FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
@lru_cache(None)
def F(sz, bold=False): return ImageFont.truetype(FB if bold else FR, sz, index=2)
INK, MUTE, LINE, PANEL, BLUE, ORANGE, GREEN, RED, GREY = (36, 50, 64), (122, 135, 148), (225, 230, 235), (243, 246, 249), (43, 143, 214), (232, 145, 45), (47, 174, 123), (229, 72, 77), (150, 158, 166)
MAPJ = json.load(open(R / "web/map.json")); HM = np.array(MAPJ["H"]); MS = min(850 / MAPJ["w"], 730 / MAPJ["h"]); MW, MH = int(MAPJ["w"] * MS), int(MAPJ["h"] * MS)
MAP = Image.fromarray(cv2.cvtColor(cv2.imread(str(R / "web/map.jpg")), cv2.COLOR_BGR2RGB)).resize((MW, MH), Image.LANCZOS)
MX, MY = 1030 + (850 - MW) // 2, 100
def g2m(x, y): p = HM @ np.array([x, y, 1.0]); return (p[0] / p[2] * MS, p[1] / p[2] * MS)

class Stage:
    def __init__(s, n):
        s.n = n; s.d = d = json.load(open(R / f"out/demo/s{n}/data.json", encoding="utf-8")); s.tape = TAPE / f"s{n}"
        s.cams = {}
        for i, c in enumerate(d["cam"]): s.cams.setdefault(c["v"][:2], []).append((c["t"], i, c["b"], c["v"]))
        s.dog = d["dog"]; s.dt = [x["t"] for x in s.dog]; s.st = [x["t"] for x in d["snaps"]]
        s.ev = [e for e in d["stream"] if e["kind"] in ("不见了", "新增", "挪动了") and not e.get("merged")]
        s.moves = []
        for e in s.ev:
            if e["kind"] != "挪动了": continue
            a, b = s.pos(e["id"], e["t"] - 0.2), s.pos(e["id"], e["t"] + 0.2)
            if a and b and math.dist(a, b) > 1: s.moves.append((e["t"], a, b))
    def ents(s, t): i = bisect.bisect_right(s.st, t) - 1; return s.d["snaps"][i]["ents"] if i >= 0 else []
    def pos(s, eid, t): return next((e["xyz"][:2] for e in s.ents(t) if e["id"] == eid), None)
    def truth(s, t): return [x for x in s.d["truth"] if x["t"] <= t][-1]["put"]
    def count(s, t):
        """现场真实有 N 件,其中多少件在记忆里有对应的一条(1.2 米内,一对一)。"""
        put = s.truth(t); live = [e["xyz"][:2] for e in s.ents(t) if e["state"] == "在位"]; prs = sorted((math.dist(p, q), k, j) for k, p in put.items() for j, q in enumerate(live)); uk, uj = set(), set()
        for dd, k, j in prs:
            if dd < 1.2 and k not in uk and j not in uj: uk.add(k); uj.add(j)
        return len(uk), len(put)
S = {n: Stage(n) for n in (1, 2, 3)}

@lru_cache(maxsize=64)
def img(path, w, h): return Image.fromarray(cv2.cvtColor(cv2.resize(cv2.imread(path), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
def wrap(dr, text, font, width):
    out, cur = [], ""
    for ch in text:
        if ch == "\n" or dr.textlength(cur + ch, font=font) > width: out.append(cur); cur = "" if ch == "\n" else ch
        else: cur += ch
    return out + [cur] if cur else out
def pill(dr, x, y, text, col, sz=24):
    w = dr.textlength(text, font=F(sz, True)) + 28; dr.rounded_rectangle([x, y, x + w, y + sz + 18], 6, fill=col); dr.text((x + 14, y + 7), text, font=F(sz, True), fill=(255, 255, 255)); return w
def halo(dr, xy, text, font, fill=INK): dr.text(xy, text, font=font, fill=fill, stroke_width=3, stroke_fill=(255, 255, 255))

def feed(im, dr, st, t, x, y, w, h, kind, hot, label):
    """一路画面:kind 是相机号('C1'…)或 'dog'。画上智能体当时认出的框。"""
    names = {e["id"]: e["name"] for e in st.ents(t)}
    if kind == "dog":
        i = bisect.bisect_right(st.dt, t) - 1
        if i < 0: i = 0
        fr = img(str(st.tape / "d" / f"{i}.jpg"), w, h); boxes = st.dog[i]["b"]; sc = w / 480
    else:
        L = st.cams[kind]; i = max(0, bisect.bisect_right([a[0] for a in L], t) - 1); fr = img(str(st.tape / "c" / f"{L[i][1]}.jpg"), w, h); boxes = L[i][2]; sc = w / 640
    im.paste(fr, (x, y)); fs = 20 if w > 600 else 15
    for b in boxes:
        x1, y1, x2, y2 = [int(v * sc) for v in b[1:5]]; dr.rectangle([x + x1, y + y1, x + x2, y + y2], outline=BLUE, width=3 if w > 600 else 2); nm = names.get(b[0])
        if nm and w > 300: tw = dr.textlength(nm, font=F(fs)); ty = max(y, y + y1 - fs - 8); dr.rectangle([x + x1, ty, x + x1 + tw + 10, ty + fs + 8], fill=BLUE); dr.text((x + x1 + 5, ty + 2), nm, font=F(fs), fill=(255, 255, 255))
    tw = dr.textlength(label, font=F(20)); dr.rounded_rectangle([x + 10, y + 10, x + tw + 30, y + 44], 5, fill=(255, 255, 255)); dr.text((x + 20, y + 13), label, font=F(20), fill=INK)
    dr.rectangle([x - 1, y - 1, x + w, y + h], outline=RED if hot else LINE, width=5 if hot else 1)

def draw_map(im, st, t, speed, o):
    ov = Image.new("RGBA", (MW, MH), (0, 0, 0, 0)); dr = ImageDraw.Draw(ov); d = st.d
    if o.get("blind"):
        for b in d["blind"]:
            for cx, cy in b["cells"]: dr.polygon([g2m(cx + a, cy + c) for a, c in ((-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25))], fill=(229, 72, 77, 120 if o["blind"] == 2 else 70))
    if st.n != 2:
        for k, c in d["cams"].items():
            L = st.cams[k]; i = max(0, bisect.bisect_right([a[0] for a in L], t) - 1); lk = c["look"][int(L[i][3][3:]) - 1]; a0 = math.atan2(lk[1] - c["p"][1], lk[0] - c["p"][0])
            dr.polygon([g2m(*c["p"][:2])] + [g2m(c["p"][0] + 12 * math.cos(a0 + q), c["p"][1] + 12 * math.sin(a0 + q)) for q in np.linspace(-0.6, 0.6, 9)], fill=(43, 143, 214, 34))
    for te, a, b in st.moves:
        if t >= te:
            pa, pb = g2m(*a), g2m(*b); dr.line([pa, pb], fill=BLUE + (255,), width=4); an = math.atan2(pb[1] - pa[1], pb[0] - pa[0]); dr.polygon([pb, (pb[0] - 20 * math.cos(an - .4), pb[1] - 20 * math.sin(an - .4)), (pb[0] - 20 * math.cos(an + .4), pb[1] - 20 * math.sin(an + .4))], fill=BLUE + (255,))
            dr.ellipse([pa[0] - 8, pa[1] - 8, pa[0] + 8, pa[1] + 8], outline=GREY + (255,), width=3)
    if st.dog and (st.n == 2 or t >= st.dt[0] - 60):
        i = max(0, bisect.bisect_right(st.dt, t) - 1); tr = [g2m(*x["p"][:2]) for x in st.dog[:i + 1]]
        if len(tr) > 1: dr.line(tr, fill=ORANGE + (200,), width=4, joint="curve")
    for k in o.get("tasks", []):
        if k.get("t") is None or t < k["t"]:
            p = g2m(*k["xy"]); rr = 22
            for a in range(0, 360, 30): dr.arc([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], a, a + 18, fill=ORANGE + (255,), width=4)
            if k["kind"] == "核实": dr.text((p[0] - 7, p[1] - 17), "?", font=F(26, True), fill=ORANGE + (255,))
    labs = []
    for e in st.ents(t):
        if e["state"] not in ("在位", "不见了"): continue
        p = g2m(*e["xyz"][:2]); dog = "狗" in e["seen_by"]; cam = any(x != "狗" for x in e["seen_by"]); col = GREEN if dog and cam else ORANGE if dog else BLUE
        if e["state"] == "不见了":
            dr.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], fill=(255, 255, 255, 255), outline=GREY + (255,), width=3); dr.line([p[0] - 13, p[1] - 13, p[0] + 13, p[1] + 13], fill=RED + (255,), width=5); dr.line([p[0] - 13, p[1] + 13, p[0] + 13, p[1] - 13], fill=RED + (255,), width=5)
        else: dr.ellipse([p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10], fill=col + (255,), outline=(255, 255, 255, 255), width=3)
        labs.append((p, e["name"], e["state"] == "不见了"))
    for e in st.ev:                                              # 刚发现变化:在那个位置闪一圈
        dv = (t - e["t"]) / speed
        if 0 <= dv < 3.5:
            q = st.pos(e["id"], e["t"] + 0.2) or st.pos(e["id"], e["t"] - 0.2)
            if q: p = g2m(*q); rr = 16 + 26 * ((dv * 1.4) % 1); dr.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], outline=RED + (int(255 * (1 - (dv * 1.4) % 1)),), width=5)
    if st.dog and (st.n == 2 or t >= st.dt[0]):
        i = max(0, bisect.bisect_right(st.dt, t) - 1); x, y, a = st.dog[i]["p"]; p = g2m(x, y); q = g2m(x + math.cos(a), y + math.sin(a)); an = math.atan2(q[1] - p[1], q[0] - p[0])
        dr.polygon([(p[0] + 20 * math.cos(an), p[1] + 20 * math.sin(an)), (p[0] + 14 * math.cos(an + 2.4), p[1] + 14 * math.sin(an + 2.4)), (p[0] + 14 * math.cos(an - 2.4), p[1] + 14 * math.sin(an - 2.4))], fill=(190, 100, 10, 255), outline=(255, 255, 255, 255))
    if st.n != 2:
        for i, (k, c) in enumerate(d["cams"].items()): p = g2m(*c["p"][:2]); dr.ellipse([p[0] - 13, p[1] - 13, p[0] + 13, p[1] + 13], fill=BLUE + (255,), outline=(255, 255, 255, 255), width=2); dr.text((p[0] - 5, p[1] - 13), str(i + 1), font=F(18, True), fill=(255, 255, 255, 255))
    if o.get("names", True):
        used = []
        for p, nm, gone in sorted(labs, key=lambda x: x[0][1]):
            tw = dr.textlength(nm, font=F(16)); x0, y0 = p[0] + 15, p[1] - 12
            if x0 + tw > MW - 4: x0 = p[0] - 15 - tw
            while any(abs(y0 - uy) < 19 and x0 < ux + uw and ux < x0 + tw for ux, uy, uw in used): y0 += 19
            used.append((x0, y0, tw)); halo(dr, (x0, y0), nm, F(17), GREY if gone else INK)
    base = MAP.convert("RGBA"); base.alpha_composite(ov); im.paste(base.convert("RGB"), (MX, MY))

def live(sn, t, speed, o):
    """一帧演示画面。o:章节名 chap、布局 lay(grid / dog / both)、字幕 scene / note、秒表 watch、问答 qa 等。"""
    st = S[sn]; im = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im)
    dr.text((40, 26), o["chap"][0], font=F(30, True), fill=BLUE); x = 40 + dr.textlength(o["chap"][0], font=F(30, True)) + 18; dr.text((x, 26), o["chap"][1], font=F(30, True), fill=INK)
    hit, n = st.count(t); o.get("cnt", True) or dr.text((0, 0), "", font=F(10)); s1 = f"现场 {n} 件物品,已记住 "; s2 = f"{hit}"; s3 = " 件"; tw = dr.textlength(s1, font=F(28)) + dr.textlength(s2, font=F(40, True)) + dr.textlength(s3, font=F(28)); x = W - 40 - tw
    if o.get("cnt", True): dr.text((x, 30), s1, font=F(28), fill=MUTE); x += dr.textlength(s1, font=F(28)); dr.text((x, 16), s2, font=F(40, True), fill=BLUE); x += dr.textlength(s2, font=F(40, True)); dr.text((x, 30), s3, font=F(28), fill=MUTE)
    dr.line([0, 84, W, 84], fill=LINE, width=1)
    hot = next((e["source"] for e in st.ev if 0 <= (t - e["t"]) / speed < 3.5), None); lay = o["lay"]
    if lay == "grid":
        cw, ch = 478, 269; y0 = 100 + (730 - 2 * ch - 14) // 2
        for i, k in enumerate(st.cams): feed(im, dr, st, t, 40 + (i % 2) * (cw + 14), y0 + (i // 2) * (ch + 14), cw, ch, k, bool(hot and hot[:2] == k), f"监控 {i + 1}")
    elif lay == "dog": feed(im, dr, st, t, 40, 101, 970, 728, "dog", hot == "狗", "机器狗看到的画面")
    else:
        feed(im, dr, st, t, 40 + (970 - 760) // 2, 101, 760, 570, "dog", hot == "狗", "机器狗看到的画面"); cw, ch = 232, 130
        for i, k in enumerate(st.cams): feed(im, dr, st, t, 40 + i * (cw + 14), 700, cw, ch, k, bool(hot and hot[:2] == k), f"监控 {i + 1}")
    if speed > 1.01: x = 40 + dr.textlength(o["chap"][0] + o["chap"][1], font=F(30, True)) + 44; s = f"快放 ×{speed:g}"; dr.rounded_rectangle([x, 28, x + dr.textlength(s, font=F(20)) + 20, 62], 5, fill=PANEL); dr.text((x + 10, 31), s, font=F(20), fill=MUTE)
    draw_map(im, st, t, speed, o)
    lx = MX + 400; ly = 100 + MH - 190                                                              # 图例放在俯视图右下的空白处
    for txt, c in (("监控相机记下的", BLUE), ("机器狗记下的", ORANGE), ("两边都看到的", GREEN)) if sn == 3 else ((("监控相机记下的", BLUE),) if sn == 1 else (("机器狗记下的", ORANGE),)):
        dr.ellipse([lx, ly + 6, lx + 18, ly + 24], fill=c); dr.text((lx + 30, ly), txt, font=F(21), fill=MUTE); ly += 36
    dr.line([lx + 1, ly + 7, lx + 17, ly + 23], fill=RED, width=4); dr.line([lx + 1, ly + 23, lx + 17, ly + 7], fill=RED, width=4); dr.text((lx + 30, ly), "不见了", font=F(21), fill=MUTE); ly += 36
    if o.get("blind"): dr.rectangle([lx, ly + 6, lx + 18, ly + 24], fill=(240, 160, 162)); dr.text((lx + 30, ly), "监控相机看不到的角落", font=F(21), fill=MUTE)
    dr.rounded_rectangle([40, 846, W - 40, 1050], 8, fill=PANEL)                                   # 下方字幕区
    if o.get("qa"):
        q, a, k = o["qa"]; w = pill(dr, 64, 866, "有人问", GREY); dr.text((64 + w + 18, 866), q[:max(1, int(len(q) * min(1, k / 0.8)))], font=F(30, True), fill=INK)
        if k > 1.2:
            w = pill(dr, 64, 926, "它回答", BLUE); ls = wrap(dr, a[:max(1, int(len(a) * min(1, (k - 1.2) / 2.2)))], F(27), W - 104 - 64 - w - 18)
            for i, l in enumerate(ls[:3]): dr.text((64 + w + 18, 928 + i * 38), l, font=F(27), fill=INK)
        return im
    if o.get("scene"):
        w = pill(dr, 64, 866, "现场", ORANGE); dr.text((64 + w + 18, 866), o["scene"], font=F(32, True), fill=INK)
    if o.get("note"):
        col = o.get("ncol", BLUE); w = pill(dr, 64, 946 if o.get("scene") else 906, "智能体", col); ls = wrap(dr, o["note"], F(32, True), W - (380 if o.get("watch") else 110) - 64 - w)
        for i, l in enumerate(ls[:2]): dr.text((64 + w + 18, (946 if o.get("scene") else 906) + i * 44 - (22 if len(ls) > 1 and not o.get("scene") else 0)), l, font=F(32, True), fill=col if col != GREY else MUTE)
    if o.get("watch"):
        secs, done = o["watch"]; col = BLUE if done else MUTE; s = f"{secs:.0f}"; dr.rounded_rectangle([W - 330, 866, W - 64, 1030], 8, fill=(255, 255, 255), outline=col, width=3)
        dr.text((W - 310, 878), "发现用时" if done else "已经过去", font=F(22), fill=MUTE); tw = dr.textlength(s, font=F(72, True)); dr.text((W - 310, 912), s, font=F(72, True), fill=col); dr.text((W - 300 + tw, 958), "秒", font=F(30), fill=col)
    return im

def card(title, lines, k, sub=None, big=False, foot=None):
    """片头 / 章节 / 收尾的文字页。k:本页已播秒数(逐条出现)。"""
    im = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im); dr.text((80, 56), "空间记忆智能体", font=F(26, True), fill=BLUE); dr.line([80, 104, W - 80, 104], fill=LINE)
    if big:
        tw = dr.textlength(title, font=F(96, True)); dr.text(((W - tw) / 2, 360), title, font=F(96, True), fill=INK)
        if sub: tw = dr.textlength(sub, font=F(44)); dr.text(((W - tw) / 2, 520), sub, font=F(44), fill=BLUE if k > 0.6 else (255, 255, 255))
        for i, l in enumerate(lines):
            if k > 1.2 + i * 0.5: tw = dr.textlength(l, font=F(32)); dr.text(((W - tw) / 2, 630 + i * 52), l, font=F(32), fill=MUTE)
    else:
        dr.rectangle([200, 236, 212, 304], fill=BLUE); dr.text((240, 226), title, font=F(64, True), fill=INK)
        if sub: dr.text((240, 322), sub, font=F(30), fill=MUTE)
        y = 420
        for i, l in enumerate(lines):
            if k > 0.5 + i * 0.75:
                hd, _, tl = l.partition("|"); dr.ellipse([244, y + 18, 262, y + 36], fill=BLUE); dr.text((290, y), hd, font=F(42, True), fill=INK)
                if tl: dr.text((290 + dr.textlength(hd, font=F(42, True)) + 24, y + 8), tl, font=F(32), fill=MUTE)
            y += 96 if len(lines) <= 5 else 84
    if foot: tw = dr.textlength(foot, font=F(24)); dr.text(((W - tw) / 2, H - 80), foot, font=F(24), fill=MUTE)
    return im
def ending(k):
    im = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im); dr.text((80, 56), "空间记忆智能体", font=F(26, True), fill=BLUE); dr.line([80, 104, W - 80, 104], fill=LINE)
    t = "同一个现场,15 件物品,记住了几件?"; dr.text(((W - dr.textlength(t, font=F(44))) / 2, 190), t, font=F(44), fill=MUTE)
    for i, (lab, c) in enumerate((("只靠监控相机", 1), ("只靠机器狗", 2), ("两者共同维护", 3))):
        if k < 0.6 + i * 1.0: continue
        st = S[c]; hit = {1: st.count(52)[0], 2: st.count(tl)[0], 3: st.count(401)[0]}[c]; x = 300 + i * 480; col = BLUE if c == 3 else INK
        if c == 3: dr.rounded_rectangle([x - 40, 300, x + 400, 640], 10, outline=BLUE, width=4)
        s = str(hit); tw = dr.textlength(s, font=F(170, True)); dr.text((x + 60, 330), s, font=F(170, True), fill=col); dr.text((x + 70 + tw, 460), "/ 15", font=F(56), fill=MUTE); tw = dr.textlength(lab, font=F(40, True)); dr.text((x + (360 - tw) / 2, 560), lab, font=F(40, True), fill=col)
    if k > 4.2:
        t = "接上摄像头,它替你记住现场每样东西在哪"; dr.text(((W - dr.textlength(t, font=F(60, True))) / 2, 730), t, font=F(60, True), fill=INK)
        t = "东西动了它知道 · 问它就答"; dr.text(((W - dr.textlength(t, font=F(40))) / 2, 830), t, font=F(40), fill=BLUE)
    t = "以上画面和数字均为仿真环境中的实际运行记录"; dr.text(((W - dr.textlength(t, font=F(24))) / 2, H - 80), t, font=F(24), fill=MUTE); return im

# ---------------- 全片编排 ----------------
CL = []                                                          # 每项 (时长秒, 画帧函数(k 秒))
def add(dur, fn): CL.append((dur, fn))
def run(sn, t0, t1, speed, base, caps=(), scene=None):
    """一段实测回放:真实时间 t0→t1,按 speed 倍快放。caps:[(从哪一刻起, {字幕})];scene:(发生时刻, 发现时刻) 用来走秒表。"""
    def fn(k):
        t = t0 + k * speed; o = dict(base)
        for tc, c in caps:
            if t >= tc: o.update(c)
        if scene and t >= scene[0]: o["watch"] = (min(t, scene[1]) - scene[0], t >= scene[1])
        return live(sn, t, speed, o)
    add((t1 - t0) / speed, fn)
def hold(sn, t, dur, base, **kw): add(dur, lambda k: live(sn, t, 1, {**base, **kw, **({"qa": (*kw["qa"], k)} if "qa" in kw else {})}))
def ev(sn, kind, i=0): return [e for e in S[sn].ev if e["kind"] == kind][i]["t"]
def mk(sn, word): return next(m["t"] for m in S[sn].d["marks"] if word in m["text"])
def qa(sn, q): return next((x["q"], x["a"].replace("\n", "")) for x in S[sn].d["qa"] if x["q"] == q)

add(4.5, lambda k: card("空间记忆智能体", [], k, sub="接上摄像头,它替你记住现场每样东西在哪", big=True))
add(6, lambda k: card("使用条件", ["接上摄像头就能用|普通监控摄像头即可", "想装在会走动的设备上|再加上能测距离、能知道自己位置的传感器", "不用提前给每样东西拍照登记|开机自己认"], k))
add(6, lambda k: card("可以用在哪", ["监控摄像头|园区、车间、仓库、展厅", "机器狗巡检", "AGV、物流车", "智能头盔、安全员随身记录仪"], k))
add(8, lambda k: card("它能做什么", ["记住|现场有哪些东西,各自在哪个区域的什么位置", "发现变化|东西被拿走、新放进来、被挪了地方,自动记下来", "有问必答|问「灭火器在哪」「今天有什么变化」,大白话回答", "多台设备合成一份记忆|你看不到的我来补", "主动派活|哪里没人看、哪样没看清,让机器狗过去看"], k))
add(6.5, lambda k: card("怎么用", ["第 1 步|接上设备", "第 2 步|给一张场地平面图,标好各区域的名字", "第 3 步|开机,它自己把现场盘点一遍", "第 4 步|之后它自己盯着,你随时可以问"], k))
add(6, lambda k: card("接下来看三段实测", ["第一章  静态设备|固定的监控相机", "第二章  动态设备|机器狗(记录仪、智能头盔同理)", "第三章  动静结合|两者共同维护一份空间记忆"], k, sub="场地:约 800 平方米的大厅,放了 15 件工业物品"))

# 第一章
C1 = {"chap": ("第一章", "静态设备 · 监控相机"), "lay": "grid"}; t_inv = mk(1, "盘点完成"); n1 = S[1].count(t_inv + 1)[0]
add(3.5, lambda k: card("第一章", ["四台固定的监控相机,各自定时转动朝向"], k, sub="静态设备:监控相机", big=True))
run(1, 4, t_inv, 5, {**C1, "note": "开机:四台监控相机把现场看一遍,记下每样东西和它的位置"})
hold(1, t_inv + 1, 2.5, C1, note=f"不到一分钟盘点完:15 件物品记住了 {n1} 件")
a, b = mk(1, "灭火器拿走"), ev(1, "不见了"); run(1, a - 2, b + 5, 2, {**C1, "cnt": False}, [(a - 2, {"note": "之后每 2 秒看一眼现场有没有变化"}), (a, {"scene": "有人拿走了灭火器", "note": "还没发现……", "ncol": GREY}), (b, {"note": "发现了:灭火器不见了", "ncol": BLUE})], (a, b))
a, b = mk(1, "铁桶"), ev(1, "新增"); run(1, a - 1, b + 5, 2, {**C1, "cnt": False}, [(a, {"scene": "有人推来一只铁桶", "note": "还没发现……", "ncol": GREY}), (b, {"note": "发现了:这里新多出一只桶", "ncol": BLUE})], (a, b))
a, b = mk(1, "纸箱"), ev(1, "挪动了"); run(1, a - 1, b + 6, 3, {**C1, "cnt": False}, [(a, {"scene": "有人把纸箱从大厅一头搬到了另一头(换了一台相机的画面)", "note": "还没发现……", "ncol": GREY}), (b, {"note": "发现了:是同一只纸箱,被挪了 29 米", "ncol": BLUE})], (a, b))
hold(1, b + 6, 7, {**C1, "cnt": False}, qa=qa(1, "灭火器在哪?"))
hold(1, b + 6, 5, {**C1, "cnt": False}, blind=2, note=f"但相机有看不到的角落(红色),东西之间也会互相挡住:还有 {15 - n1} 件它没记到", ncol=RED)

# 第二章
C2 = {"chap": ("第二章", "动态设备 · 机器狗(记录仪、智能头盔同理)"), "lay": "dog"}; t_lap = mk(2, "第一圈走完"); tl = t_lap - 2; n2 = S[2].count(tl)[0]
add(4, lambda k: card("第二章", ["本片以机器狗为例。随身记录仪、智能头盔这类会走动的设备,用法相同"], k, sub="动态设备:机器狗 · 记录仪 · 智能头盔", big=True))
run(2, 3, tl, 12, {**C2, "note": "机器狗沿巡检路线走一圈,不用停下来,边走边记"})
hold(2, tl, 2.5, C2, note=f"走完一圈:15 件物品记住了 {n2} 件")
hold(2, t_lap + 1, 3.5, {**C2, "cnt": False}, scene="机器狗走远后:有人拿走了配电箱,又把周转箱搬到了别处", note="机器狗往回走,顺路核对记住的东西还在不在")
a, b, c = ev(2, "挪动了") , ev(2, "不见了"), t_lap + 1
run(2, c + 18, b + 8, 5, {**C2, "cnt": False}, [(c, {"scene": "有人拿走了配电箱,又把周转箱搬到了别处", "note": "机器狗往回走,顺路核对记住的东西还在不在"}), (a, {"note": "发现了:红色周转箱被挪了 8.6 米"}), (b, {"note": "发现了:原来放在这儿的灰色箱子(配电箱)不见了"})])
hold(2, b + 8, 8, {**C2, "cnt": False}, qa=qa(2, "今天现场有什么变化?"))

# 第三章
C3 = {"chap": ("第三章", "动静结合 · 共同维护一份空间记忆"), "blind": 1}; TK = [k for k in S[3].d["tasks"] if k.get("t")]; t_task = mk(3, "相机盘点完"); t_done = mk(3, "派的活干完了"); n3a, n3b = S[3].count(t_task)[0], S[3].count(t_done + 1)[0]
nb, nv = sum(k["kind"] == "盲区" for k in TK), sum(k["kind"] == "核实" for k in TK)
add(4, lambda k: card("第三章", ["监控相机和机器狗看到的,记进同一份记忆"], k, sub="动静结合:共同维护一份空间记忆", big=True))
run(3, 4, t_task, 6, {**C3, "lay": "grid", "note": "先由监控相机把现场看一遍"})
hold(3, t_task, 5, {**C3, "lay": "grid"}, blind=2, tasks=TK, note=f"相机记住了 {n3a} 件。智能体给机器狗派活:去看 {nb} 处相机看不到的角落,走近确认 {nv} 样没看清的东西")
run(3, t_task, t_done, 14, {**C3, "lay": "both", "tasks": TK, "note": "机器狗按派的活一处处去看:相机看不到的它来补,相机没看清的它来确认"})
hold(3, t_done + 1, 3, {**C3, "lay": "both"}, note=f"监控相机 + 机器狗:15 件物品记住了 {n3b} 件")
a, b = mk(3, "灭火器拿走"), ev(3, "不见了", 0); run(3, a - 1, b + 4, 1.5, {**C3, "lay": "grid", "cnt": False}, [(a, {"scene": "有人拿走了灭火器(相机看得到的地方)", "note": "还没发现……", "ncol": GREY}), (b, {"note": "监控相机发现了:红色灭火器不见了", "ncol": BLUE})], (a, b))
a, b = mk(3, "纸箱"), ev(3, "挪动了"); run(3, a - 1, b + 4, 1.5, {**C3, "lay": "grid", "cnt": False}, [(a, {"scene": "有人把纸箱从大厅一头搬到了另一头", "note": "还没发现……", "ncol": GREY}), (b, {"note": "监控相机发现了:纸箱被挪了 29 米", "ncol": BLUE})], (a, b))
a, b = mk(3, "盲区里的周转箱"), ev(3, "不见了", 2); run(3, a - 1, b + 10, 4, {**C3, "lay": "both", "cnt": False}, [(a, {"scene": "相机看不到的角落里,周转箱被人拿走了", "note": "相机看不到这里。智能体让机器狗过去看一眼", "ncol": GREY}), (b, {"note": "机器狗到场发现了:红色周转箱不见了", "ncol": BLUE})], (a, b))
hold(3, b + 10, 9, {**C3, "lay": "both", "cnt": False}, qa=qa(3, "周转箱还在吗?"))
add(9, ending)
assert (n1, n2, n3a, n3b) == (S[1].d["res"][0]["hit"], S[2].d["res"][0]["hit"], S[3].d["res"][0]["hit"], S[3].d["res"][1]["hit"]), (n1, n2, n3a, n3b)      # 片中的数字要和实测评估一致

TOT = sum(d for d, _ in CL)
def frame(ts):
    for d, fn in CL:
        if ts < d: return fn(ts)
        ts -= d
    return CL[-1][1](CL[-1][0])
if __name__ == "__main__":
    out = sys.argv[1]; print(f"全片 {TOT:.0f} 秒;各段:", [round(d, 1) for d, _ in CL], flush=True)
    if "--shots" in sys.argv:
        Path(out).mkdir(parents=True, exist_ok=True); step = float(sys.argv[sys.argv.index("--shots") + 1]); ts = step / 2
        while ts < TOT: frame(ts).save(f"{out}/{int(ts):04d}.png"); ts += step
        sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    N = int(TOT * FPS)
    for i in range(N):
        ff.stdin.write(frame(i / FPS).tobytes())
        if i % 250 == 0: print(f"{i}/{N}", flush=True)
    ff.stdin.close(); ff.wait(); print("写好", out)
