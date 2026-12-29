# -*- coding: utf-8 -*-
"""大模型接口:任何兼容 OpenAI chat/completions 的服务都能接(本机 Qwen、DeepSeek、其他)。换模型只改 config.yaml 的 llm 一节。"""
import base64, json, re, time
from pathlib import Path
import cv2, numpy as np, requests, yaml
ROOT = Path(__file__).resolve().parents[1]
def load_cfg():
    c = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["llm"]
    if c.get("from_file"):                                     # 密钥不抄进本工程:从指定的 yaml 里读 llm 一节
        src = yaml.safe_load(Path(c["from_file"]).expanduser().read_text(encoding="utf-8"))["llm"]; c = {**{k: src[k] for k in ("base_url", "model", "api_key") if k in src}, **{k: v for k, v in c.items() if k != "from_file"}}
    return c
def parse_json(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S); m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S); t = m.group(1) if m else t
    i = min([k for k in (t.find("["), t.find("{")) if k >= 0], default=-1)
    if i < 0: return None
    try: return json.loads(t[i:max(t.rfind("]"), t.rfind("}")) + 1])
    except json.JSONDecodeError: pass
    out = []                                                    # 被截断或夹了杂字:把能读出来的一个个对象捞出来
    for m in re.finditer(r"\{[^{}]*\}", t):
        try: out.append(json.loads(m.group(0)))
        except json.JSONDecodeError: pass
    return out or None
class LLM:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_cfg(); self.http = requests.Session(); self.http.trust_env = False; self.calls = 0; self.seconds = 0.0; self.log = []
    def ask(self, system, text, images=(), max_tokens=900, width=1280, temperature=0.0, tag=""):
        content = [{"type": "text", "text": text}]
        for im in images:
            if im.shape[1] > width: im = cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()}})
        body = {"model": self.cfg["model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": temperature, **(self.cfg.get("extra_body") or {})}
        t0 = time.time(); r = self.http.post(self.cfg["base_url"].rstrip("/") + "/chat/completions", json=body, timeout=(5, 180), headers={"Authorization": f"Bearer {self.cfg.get('api_key') or 'none'}"}); r.raise_for_status()
        out = r.json()["choices"][0]["message"]["content"]; dt = time.time() - t0; self.calls += 1; self.seconds += dt; self.log.append({"tag": tag, "s": round(dt, 2), "n_img": len(images), "out": out[:2000]}); return out
    def ask_json(self, *a, **k): return parse_json(self.ask(*a, **k))
