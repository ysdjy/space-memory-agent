# -*- coding: utf-8 -*-
"""空间记忆智能体:一份记忆 + 若干路画面来源 + 问答。"""
import json
from .memory import SpatialMemory
P_ASK = ("你是一个现场的空间记忆助手。下面是你记住的东西(JSON,每项有名称、所在区域 area、区域内大概位置 where、坐标 xyz(米)、状态 state、可信度 conf、被哪些设备看到过)和最近的变化记录。"
         "根据它回答使用者的问题:说清楚东西在哪个区域的大概什么位置;如果它不见了或被挪动过要说明;记忆里没有就直说没有,不要编。回答用一两句大白话,不要用列表和加粗,不要重复念坐标以外的技术字段。\n记忆:{mem}\n固定相机看不到的盲区(区域、大概位置、面积):{blind}\n变化记录:{ev}\n现在的时刻:{t} 秒")
class SpaceAgent:
    def __init__(self, site, llm):
        self.mem = SpatialMemory(site); self.llm = llm; self.blind = []
    def ask(self, q, t=0.0):
        tb = [{k: e[k] for k in ("id", "name", "also", "area", "where", "xyz", "state", "conf", "seen_by")} for e in self.mem.table()]
        return self.llm.ask(P_ASK.format(mem=json.dumps(tb, ensure_ascii=False), ev=json.dumps([{k: e[k] for k in ("t", "kind", "name", "text")} for e in self.mem.events if e["kind"] != "登记"][-30:], ensure_ascii=False), blind=json.dumps([[*self.mem.where(b["xy"]), f"{b['area']:.0f}平方米"] for b in self.blind], ensure_ascii=False), t=round(t)), q, max_tokens=600, tag="问答")
    def tasks(self, blind, t, conf=0.75, mobile="狗"):
        """给移动设备派活:相机看不到的成片盲区要去看;相机看到了但没把握的东西要走近核实;相机报「不见了」的东西去盲区找一找。"""
        out = [{"kind": "盲区", "xy": b["xy"], "why": f"固定相机看不到的一片,约 {b['area']:.0f} 平方米"} for b in blind]
        for e in self.mem.present():
            if e.conf < conf and mobile not in e.sources: out.append({"kind": "核实", "id": e.id, "name": e.name, "xy": [float(e.xyz[0]), float(e.xyz[1])], "why": f"「{e.name}」可信度只有 {e.conf:.2f}(" + ("只有一台相机看到" if len(e.sources) < 2 else "离相机远、画面里小") + ")"})
        return out
