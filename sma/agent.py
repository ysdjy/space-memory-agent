# -*- coding: utf-8 -*-
"""空间记忆智能体:一份记忆 + 若干路画面来源 + 问答。"""
import json
from .memory import SpatialMemory
P_ASK = ("你是一个现场的空间记忆助手。下面是你记住的东西(JSON,每项有名称、所在区域 area、区域内大概位置 where、坐标 xyz(米)、状态 state、可信度 conf、被哪些设备看到过)和最近的变化记录。"
         "根据它回答使用者的问题:说清楚东西在哪个区域的大概什么位置;如果它不见了或被挪动过要说明;记忆里没有就直说没有,不要编。回答用一两句大白话,不要用列表和加粗,不要重复念坐标以外的技术字段。\n记忆:{mem}\n变化记录:{ev}\n现在的时刻:{t} 秒")
class SpaceAgent:
    def __init__(self, site, llm):
        self.mem = SpatialMemory(site); self.llm = llm
    def ask(self, q, t=0.0):
        tb = [{k: e[k] for k in ("id", "name", "also", "area", "where", "xyz", "state", "conf", "seen_by")} for e in self.mem.table()]
        return self.llm.ask(P_ASK.format(mem=json.dumps(tb, ensure_ascii=False), ev=json.dumps([{k: e[k] for k in ("t", "kind", "name", "text")} for e in self.mem.events if e["kind"] != "登记"][-30:], ensure_ascii=False), t=round(t)), q, max_tokens=300, tag="问答")
