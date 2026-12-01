# -*- coding: utf-8 -*-
"""Flask Web 控制台：输入指令 → 真实 Agent 流程（可连 Unity）→ 实时终端日志。

运行：
  python web_server.py               # 连接 Unity（等待 Unity 握手）后启动
  python web_server.py --no-unity    # 不连 Unity（测试 UI 用）
浏览器打开 http://localhost:5000
"""
import argparse
import contextlib
import json
import os
import queue
import threading

from flask import Flask, Response, jsonify, render_template, request, send_file

_TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "templates")
app = Flask(__name__, template_folder=_TEMPLATES)

agent = None
agent_ready = False
_agent_lock = threading.Lock()


class LogStream:
    """把 print 输出转发到队列，供 SSE 实时推送。"""

    def __init__(self):
        self.q = queue.Queue()

    def write(self, s):
        if s:
            self.q.put(s)

    def flush(self):
        pass


def _latest_keyframe_path():
    """返回 data/captures 下最新一张关键帧图片路径（无则返回 None）。"""
    cap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "captures")
    if not os.path.isdir(cap_dir):
        return None
    jpgs = [os.path.join(cap_dir, f) for f in os.listdir(cap_dir)
            if f.lower().endswith(".jpg")]
    if not jpgs:
        return None
    return max(jpgs, key=os.path.getmtime)


def init_agent(connect_unity: bool) -> None:
    global agent, agent_ready
    with _agent_lock:
        if agent is None:
            from main import IndustrialAgent
            agent = IndustrialAgent(use_llm=True, connect_unity=connect_unity)
            agent_ready = True
            print("[Web] Agent 初始化完成，Unity 已连接"
                  if connect_unity else "[Web] Agent 初始化完成（未连接 Unity）")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    connected = bool(agent and getattr(agent, "bridge", None) and agent.bridge.connected)
    return jsonify({"ready": agent_ready, "unity_connected": connected})


@app.route("/latest_keyframe")
def latest_keyframe():
    """返回最新一张关键帧图片（data/captures 下最新 .jpg）。"""
    p = _latest_keyframe_path()
    if not p:
        return jsonify({"error": "暂无关键帧"}), 404
    return send_file(p, mimetype="image/jpeg")


@app.route("/keyframes")
def keyframes():
    """返回关键帧列表（data/captures 下 jpg，含 phase/图片URL/视觉判断）。"""
    cap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "captures")
    # capture_id -> 最近视觉判断
    verdicts = {}
    events = agent.bridge.get_recent_events() if (agent and agent.bridge) else []
    for e in reversed(events):
        if e.get("type") == "inspection_decision" and e.get("capture_id"):
            verdicts.setdefault(e["capture_id"], e)
    items = []
    if os.path.isdir(cap_dir):
        jpgs = sorted([f for f in os.listdir(cap_dir) if f.lower().endswith(".jpg")],
                      key=lambda f: os.path.getmtime(os.path.join(cap_dir, f)), reverse=True)
        for f in jpgs[:20]:
            base = os.path.splitext(f)[0]
            phase = "kf"
            meta = os.path.join(cap_dir, base + ".json")
            if os.path.exists(meta):
                try:
                    with open(meta, encoding="utf-8") as mf:
                        phase = json.load(mf).get("phase") or "kf"
                except Exception:
                    phase = "kf"
            v = verdicts.get(base) or {}
            items.append({"id": base, "phase": str(phase), "url": "/kf_img/" + f,
                          "decision": v.get("decision", ""), "reason": v.get("reason", ""),
                          "source": v.get("source", ""), "arm_state": v.get("arm_state", "")})
    return jsonify(items)


@app.route("/inspection")
def inspection():
    """返回最近的视觉判断(inspection_decision)：决策 + 原因。"""
    events = agent.bridge.get_recent_events() if (agent and agent.bridge) else []
    res = [e for e in reversed(events) if e.get("type") == "inspection_decision"]
    if not res:
        return jsonify({"decision": "-", "reason": "暂无视觉判断", "phase": "-",
                        "source": "-", "reason_codes": []})
    e = res[0]
    return jsonify({"decision": e.get("decision", "-"), "reason": e.get("reason", ""),
                    "phase": e.get("phase", "-"), "source": e.get("source", "-"),
                    "reason_codes": e.get("reason_codes", []), "arm_state": e.get("arm_state", "")})


@app.route("/capture_keyframe")
def capture_keyframe_route():
    """旁路请求关键帧：单独给 Unity 发 capture_keyframe，不打断当前任务。"""
    if agent is None:
        return jsonify({"error": "Agent 未初始化"}), 503
    if not (agent.bridge and agent.bridge.connected):
        return jsonify({"error": "Unity 未连接"}), 503
    phase = request.args.get("phase", "Manual")
    try:
        from src.tools import execution as exec_mod
        exec_mod.set_bridge(agent.bridge)
        res = exec_mod.capture_keyframe(phase)
        return jsonify({"ok": True, "result": res, "message": "已请求采集关键帧"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/speech", methods=["POST"])
def speech():
    """接收前端录音(wav) → 百度短语音识别 → 返回文字。"""
    f = request.files.get("audio")
    if f is None:
        return jsonify({"error": "未收到音频"}), 400
    audio = f.read()
    fmt = request.form.get("format", "wav")
    try:
        rate = int(request.form.get("rate", "16000"))
    except ValueError:
        rate = 16000
    try:
        from src.speech_asr import speech_to_text
        text = speech_to_text(audio, fmt=fmt, rate=rate)
        return jsonify({"text": text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/kf_img/<name>")
def kf_img(name):
    cap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "captures")
    p = os.path.join(cap_dir, os.path.basename(name))
    if not os.path.exists(p):
        return jsonify({"error": "not found"}), 404
    return send_file(p, mimetype="image/jpeg")


@app.route("/run")
def run_cmd():
    instruction = request.args.get("instruction", "").strip()
    if not instruction:
        return jsonify({"error": "指令为空"}), 400
    if agent is None:
        return jsonify({"error": "Agent 未初始化"}), 503

    ls = LogStream()

    def worker():
        with contextlib.redirect_stdout(ls):
            try:
                agent.run(instruction)
            except Exception as e:
                ls.write(f"\n[ERROR] {e}\n")
        ls.write("\n[RUN_DONE]\n")
        ls.q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            item = ls.q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return Response(gen(), mimetype="text/event-stream")


INDEX_HTML = '''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>工业智能体控制台</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; margin: 20px; background: #f5f6fa; }
  h1 { text-align: center; }
  .bar { display: flex; gap: 10px; margin: 16px 0; }
  #cmd { flex: 1; padding: 12px; font-size: 16px; border-radius: 6px; border: 1px solid #ccc; }
  #run { padding: 12px 24px; font-size: 16px; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; }
  #run:hover { background: #1d4ed8; }
  #status { padding: 6px 12px; border-radius: 6px; font-size: 14px; display: inline-block; }
  .ready { background: #dcfce7; color: #166534; }
  .wait { background: #fef9c3; color: #854d0e; }
  .err { background: #fee2e2; color: #991b1b; }
  pre { background: #111827; color: #e5e7eb; padding: 16px; border-radius: 8px; height: 32vh; overflow: auto; white-space: pre-wrap; font-size: 13px; }
  .layout { display: flex; gap: 16px; align-items: flex-start; }
  .layout .col { flex: 1; min-width: 0; }
  #kf { max-width: 100%; border: 1px solid #ccc; border-radius: 6px; display: none; }
  .stage { margin: 16px 0; padding: 16px; background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; min-height: 22vh; }
  .stage .name { font-size: 32px; font-weight: bold; color: #2563eb; }
  .stage .info { margin-top: 10px; font-size: 14px; color: #333; white-space: pre-wrap; line-height: 1.6; max-height: 18vh; overflow: auto; }
</style>
</head>
<body>
<h1>🤖 工业智能体控制台</h1>
<div id="status" class="wait">连接状态：等待...</div>
<div class="bar">
  <input id="cmd" placeholder="输入自然语言指令，例如：生成3个方块 / 帮我把所有方块装箱">
  <button id="run"> 运行</button>
</div>
<div class="stage">
  <div class="name" id="stageName">等待运行...</div>
  <div class="info" id="stageInfo"></div>
</div>
<div class="layout">
  <div class="col">
    <h3>终端日志</h3>
    <pre id="log"></pre>
  </div>
  <div class="col">
    <h3>关键帧图片</h3>
    <img id="kf" alt="暂无关键帧">
  </div>
</div>
<script>  function refreshStatus(){
    fetch("/status").then(r=>r.json()).then(d=>{
      var el=document.getElementById("status");
      if(d.unity_connected){ el.className="ready"; el.textContent="Unity 已连接 ✔ 可输入指令执行"; }
      else if(d.ready){ el.className="err"; el.textContent="Agent 就绪，但 Unity 未连接（执行可能报错）"; }
      else { el.className="wait"; el.textContent="等待 Agent/Unity 连接..."; }
    });
  }
  refreshStatus();
  setInterval(refreshStatus, 2000);

  function refreshKeyframe(){
    var img = document.getElementById("kf");
    img.src = "/latest_keyframe?t=" + Date.now();
    img.style.display = "block";
    img.onerror = function(){ img.style.display = "none"; };
  }
  setInterval(refreshKeyframe, 3000);

  var STAGES = ["感知", "决策", "执行", "反思"];
  var STAGE_ING = ["感知中", "决策中", "执行中", "反思中"];
  var stageIdx = -1;
  function showStage(idx){
    stageIdx = idx;
    var name = document.getElementById("stageName");
    var info = document.getElementById("stageInfo");
    if(idx >= 0){
      name.textContent = STAGE_ING[idx];
      info.textContent = "";
    } else {
      name.textContent = "等待运行...";
      info.textContent = "";
    }
  }
  function detectStage(data){
    if(data.indexOf("[模块1-指令解析]") >= 0 || data.indexOf("感知") >= 0) return 0;
    if(data.indexOf("[模块2-任务分解]") >= 0) return 1;
    if(data.indexOf("[模块3-执行]") >= 0) return 2;
    if(data.indexOf("[模块4-反思]") >= 0) return 3;
    return -1;
  }

  document.getElementById("run").onclick = function(){
    var cmd = document.getElementById("cmd").value.trim();
    if(!cmd){ alert("请输入指令"); return; }
    var log = document.getElementById("log");
    log.textContent = "";
    showStage(-1);
    var es = new EventSource("/run?instruction=" + encodeURIComponent(cmd));
    es.onmessage = function(e){
      var data = JSON.parse(e.data);
      log.textContent += data;
      log.scrollTop = log.scrollHeight;
      var st = detectStage(data);
      if(st >= 0){
        showStage(st);
      } else if(stageIdx >= 0){
        var info = document.getElementById("stageInfo");
        info.textContent += data;
        info.scrollTop = info.scrollHeight;
      }
      if(data.indexOf("[RUN_DONE]") >= 0){ es.close(); }
    };
    es.onerror = function(){ es.close(); };
  };
</script>
</body>
</html>
'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-unity", action="store_true", help="不连接 Unity（测试 UI 用）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    init_agent(connect_unity=not args.no_unity)
    print(f"[Web] 打开浏览器访问 http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)