# -*- coding: utf-8 -*-
"""空间记忆智能体:一份记忆 + 若干路画面来源 + 问答。"""
import json
from .memory import SpatialMemory
P_ASK = ("你是一个现场的空间记忆助手。下面是你记住的东西(JSON,每项有名称、所在区域 area、区域内大概位置 where、坐标 xyz(米)、状态 state、可信度 conf、被哪些设备看到过)和最近的变化记录。"
         "根据它回答使用者的问题:说清楚东西在哪个区域的大概什么位置;如果它不见了或被挪动过要说明;使用者的叫法可能和你记的名称不一样(比如他说「周转箱」,你记的是「红色塑料筐」):按颜色、形状、用途找最可能的那一项,回答时带上你记的名称;确实没有相近的才说没有,不要编。state 是「不见了」的东西要明确说它已经不在原处、什么时候发现的。kind 是「登记」的记录只是第一次看到,不算变化。回答用一两句大白话,不要用列表和加粗,不要念坐标、编号和技术字段。记录里的时间是开机后的秒数,说时间时换成「开机后几分几秒」。可信度低于 0.7 的东西,提一句「这个还不太确定」。\n记忆:{mem}\n固定相机看不到的盲区(区域、大概位置、面积):{blind}\n变化记录:{ev}\n现在的时刻:{t} 秒")
def answer(llm, q, table, events, blind, t):
    """问答只依赖三样:物品表、变化记录、盲区说明。所以拿任何一个时刻存下来的记忆都能问。"""
    tb = [{k: e[k] for k in ("id", "name", "also", "area", "where", "xyz", "state", "conf", "seen_by")} for e in table]
    ev = [{k: e[k] for k in ("t", "kind", "name", "text")} for e in events if e["kind"] not in ("登记", "核实")][-30:]
    return llm.ask(P_ASK.format(mem=json.dumps(tb, ensure_ascii=False), ev=json.dumps(ev, ensure_ascii=False), blind=json.dumps(blind, ensure_ascii=False), t=round(t)), q, max_tokens=600, tag="问答")
class SpaceAgent:
    def __init__(self, site, llm):
        self.mem = SpatialMemory(site); self.llm = llm; self.blind = []
    def ask(self, q, t=0.0): return answer(self.llm, q, self.mem.table(), self.mem.events, [[*self.mem.where(b["xy"]), f"{b['area']:.0f}平方米"] for b in self.blind], t)
    def tasks(self, blind, t, conf=0.75, mobile="狗"):
        """给移动设备派活:相机看不到的成片盲区要去看;相机看到了但没把握的东西要走近核实;相机报「不见了」的东西去盲区找一找。"""
        out = [{"kind": "盲区", "xy": b["xy"], "why": f"固定相机看不到的一片,约 {b['area']:.0f} 平方米"} for b in blind]
        for e in self.mem.present():
            if e.conf < conf and mobile not in e.sources: out.append({"kind": "核实", "id": e.id, "name": e.name, "xy": [float(e.xyz[0]), float(e.xyz[1])], "why": f"「{e.name}」可信度只有 {e.conf:.2f}(" + ("只有一台相机看到" if len(e.sources) < 2 else "离相机远、画面里小") + ")"})
        return out
