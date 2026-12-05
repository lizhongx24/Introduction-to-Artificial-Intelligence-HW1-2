"""运行：python code/calculation/visualizer.py。"""

from __future__ import annotations
import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from generator import check_answer, generate_question, identity

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data, mime="application/json; charset=utf-8"):
        raw = (
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            if isinstance(data, (dict, list))
            else data
        )
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if urlparse(self.path).path == "/":
            self.respond(
                200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        else:
            self.respond(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1000000:
                raise ValueError("请求过大。")
            p = json.loads(self.rfile.read(length))
            if self.path == "/api/question":
                ident = identity(**p)
                self.respond(200, generate_question(ident)[0])
            elif self.path == "/api/check":
                self.respond(
                    200,
                    check_answer(
                        p["identity"], p.get("answers", {}), p.get("section_id")
                    ),
                )
            else:
                self.respond(404, {"error": "not found"})
        except (ValueError, TypeError, KeyError) as exc:
            self.respond(400, {"error": str(exc)})

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"计算题界面已启动：{url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
