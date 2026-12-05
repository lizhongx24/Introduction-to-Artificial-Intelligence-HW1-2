"""本地实验控制台。所有训练和搜索都调用当前目录中的学生实现。"""

from __future__ import annotations
import argparse
import copy
import json
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from workflow import (
    ROOT,
    RESULTS,
    Cancelled,
    load_config,
    training,
    evaluation,
    load_stage,
    make_case,
)
from env.go.go_env import GoGame
from self_check import run_checks

LOCK = threading.RLock()
JOB = {
    "id": 0,
    "status": "idle",
    "message": "已载入已有实验记录" if (RESULTS / "training.json").exists() else "尚未运行",
    "events": [],
    "result": None,
    "error": "",
}
CANCEL = threading.Event()
GAME = {"moves": [], "version": 0}


def game_env():
    c = load_config()
    env = GoGame(c["n"], c["obs_mode"])
    env.reset()
    for a in GAME["moves"]:
        env.step(a)
    return env


def game_state():
    env = game_env()
    return dict(
        board=env.board_array.tolist(),
        player=env.current_player,
        done=env.ended,
        mask=(np.zeros(env.action_space_size) if env.ended else env.action_mask).tolist(),
        moves=list(GAME["moves"]),
        version=GAME["version"],
    )


def results():
    out = {}
    for name in ["training", "evaluation", "case"]:
        path = RESULTS / (name + ".json")
        if path.exists():
            try:
                out[name] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    log = out.get('training')
    if log and log['config'] != load_config():
        return {}
    if log and log.get('rounds'):
        out['round_1'] = log['rounds'][0]
        for iteration in [10,20,30,40]:
            if iteration<=len(log['rounds']): out[f'round_{iteration}']=log['rounds'][iteration-1]
        out['final'] = log['rounds'][-1]
        for name in ['evaluation', 'case']:
            if out.get(name, {}).get('run_id') != log['run_id']:
                out.pop(name, None)
    return out


def export_status(c, records):
    """仅允许导出当前配置下同一次完整实验的记录。调用方持有 LOCK。"""
    if JOB['status'] == 'running':
        return dict(ready=False, message='任务正在运行，请等待训练与评测全部完成后再导出。')
    t = records.get('training', {})
    rounds = t.get('rounds', [])
    if (t.get('config') != c or not t.get('run_id')
            or [r.get('iteration') for r in rounds] != list(range(1, c['iterations'] + 1))):
        return dict(ready=False, message='请先完成步骤 3“迭代自博弈训练”，再完成步骤 4“模型比较与案例”后导出。')
    e, case = records.get('evaluation', {}), records.get('case', {})
    expected = {'initial', 'round_1', 'final'}
    rows = e.get('rows', [])
    cases = case.get('cases', {})
    stages = expected | {f'round_{i}' for i in [10, 20, 30, 40] if i <= c['iterations']}
    complete = (
        e.get('config') == c
        and e.get('run_id') == case.get('run_id') == t['run_id']
        and len(rows) == 3 and {r.get('stage') for r in rows} == expected
        and all(r.get('games') == 2 * c['eval_pairs'] for r in rows)
        and stages <= cases.keys()
        and all(len(cases[s].get('events', [])) == c['n_search'] for s in stages)
        and all(r.get('model_hash') and r['model_hash'] == cases[r['stage']].get('model_hash') for r in rows)
        and cases.get('round_1', {}).get('model_hash') == rounds[0].get('model_hash')
        and cases.get('final', {}).get('model_hash') == rounds[-1].get('model_hash')
    )
    if not complete:
        return dict(ready=False, message='训练记录已就绪；请完成步骤 4“模型比较与案例”，确保评测与案例对应本次训练后再导出。')
    return dict(ready=True, message='训练、评测与固定案例记录完整，可以导出。')


def start(kind, stage="initial"):
    global CANCEL
    with LOCK:
        if JOB["status"] == "running":
            raise ValueError("已有任务运行，请等待或取消。")
        if kind not in ["check", "training", "evaluation", "search"]:
            raise ValueError("未知任务。")
        CANCEL = threading.Event()
        cancel_event = CANCEL
        job_id = JOB["id"] + 1
        JOB.update(
            id=job_id,
            status="running",
            message="正在启动…",
            events=[],
            result=None,
            error="",
        )
        snapshot = game_env() if kind == "search" else None
        game_version = GAME["version"]
        prefix = list(GAME["moves"])

    def check_cancel():
        if cancel_event.is_set():
            raise Cancelled("已取消；未完成棋局不会形成训练标签。")

    def progress(event):
        check_cancel()
        with LOCK:
            if JOB["id"] == job_id:
                JOB["message"] = event["message"]
                JOB["events"].append(event)
                JOB["events"] = JOB["events"][-100:]

    def worker():
        try:
            c = load_config()
            if kind == "check":
                result = run_checks(progress, check_cancel)
            elif kind == "training":
                result = training(c, progress, check_cancel)
            elif kind == "evaluation":
                result = evaluation(c, progress, check_cancel)
            else:
                if snapshot.ended:
                    raise ValueError("当前棋局已结束，请新开一局。")
                result = make_case(
                    load_stage(stage), snapshot, c, stage, prefix, check_cancel
                )
                result["game_version"] = game_version
            check_cancel()
            with LOCK:
                if JOB["id"] == job_id:
                    message = "任务完成"
                    if kind == "check":
                        passed, total = result["passed"], result["total"]
                        message = f"自检完成：{passed}/{total} 项通过"
                        if passed < total:
                            message += "；请修改代码、重启服务后重新检查。"
                        else:
                            message += "；全部通过，可继续训练。"
                    JOB.update(status="done", message=message, result=result)
        except Cancelled as exc:
            with LOCK:
                if JOB["id"] == job_id:
                    JOB.update(status="cancelled", message=str(exc))
        except Exception:
            with LOCK:
                if JOB["id"] == job_id:
                    JOB.update(
                        status="error",
                        message="任务失败：请检查下方具体异常",
                        error=traceback.format_exc(),
                    )

    threading.Thread(target=worker, daemon=True).start()
    return dict(job_id=job_id)


class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, mime="application/json; charset=utf-8"):
        body = (
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            if isinstance(data, (dict, list))
            else data
        )
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(
                200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        if self.path in ["/api/status", "/api/export"]:
            with LOCK:
                c, records = load_config(), results()
                export = export_status(c, records)
                if self.path == "/api/export":
                    if not export['ready']:
                        return self.send(409, {'error': export['message']})
                    return self.send(200, dict(format='AI2026_HW2_experiments', config=c, results=records))
                return self.send(
                    200,
                    dict(
                        job=copy.deepcopy(JOB),
                        game=game_state(),
                        config=c,
                        results=records,
                        export=export,
                    ),
                )
        self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1000000:
                raise ValueError("请求过大。")
            p = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/run":
                return self.send(200, start(p["kind"], p.get("stage", "initial")))
            if self.path == "/api/cancel":
                CANCEL.set()
                return self.send(200, {"ok": True})
            if self.path == "/api/game":
                with LOCK:
                    if p.get("new"):
                        CANCEL.set()
                        GAME["moves"] = []
                        GAME["version"] += 1
                    else:
                        if JOB["status"] == "running":
                            raise ValueError("请等待当前任务结束再落子。")
                        if p.get("version") != GAME["version"]:
                            raise ValueError("棋局已变化，请重新搜索或刷新。")
                        env = game_env()
                        action = int(p["action"])
                        if (
                            env.ended
                            or not 0 <= action < env.action_space_size
                            or not env.action_mask[action]
                        ):
                            raise ValueError("该动作不合法。")
                        env.step(action)
                        GAME["moves"].append(action)
                        GAME["version"] += 1
                    return self.send(200, game_state())
            self.send(404, {"error": "not found"})
        except (ValueError, TypeError, KeyError) as exc:
            self.send(400, {"error": str(exc)})
        except Exception:
            self.send(500, {"error": traceback.format_exc()})

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8768)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    s = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{s.server_port}/"
    print("实验控制台：" + url, flush=True)
    if not a.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        CANCEL.set()
    finally:
        s.server_close()


if __name__ == "__main__":
    main()
