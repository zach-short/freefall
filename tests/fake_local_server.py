"""A stand-in for llama-server, mlx_lm.server and whisper-server in tests.

    python fake_local_server.py KIND PORT

Listens on 127.0.0.1 only and speaks the small part of the OpenAI HTTP API
that Reach uses. KIND: llama (planner), mlx (decider), whisper (speech).
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KIND, PORT = sys.argv[1], int(sys.argv[2])
CALLS = {"chat": 0}
HEARD = "click the search field and put a note on it"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _send(self, body: bytes, kind="application/json"):
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(b'{"data": [], "status": "ok"}')

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        if self.path.endswith("/audio/transcriptions"):
            self._send(json.dumps({"text": HEARD}).encode())
            return
        req = json.loads(raw or b"{}")
        messages = req.get("messages", [])
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        if isinstance(system, list):
            system = " ".join(p.get("text", "") for p in system)
        if '{"answers"' in system:  # the decider (text only, like Qwen here): a calm answer to every question
            assert isinstance(messages[-1]["content"], str), "the text-only decider got an image"
            questions = json.loads(messages[-1]["content"])["questions"]
            rows = []
            for q in questions:
                row = {"name": q["name"], "type": q["type"]}
                if q["type"] == "predicate":
                    row["probability"] = 0.95 if q["name"] == "step_done" else 0.02
                elif q["type"] == "choice":
                    row["choice"] = q["options"][0]
                    row["probabilities"] = {o: (1.0 if o == q["options"][0] else 0.0) for o in q["options"]}
                else:
                    row["score"] = 0
                rows.append(row)
            text = json.dumps({"answers": rows})
        else:  # the planner: act on the first turn, finish on the second
            CALLS["chat"] += 1
            text = 'click 64 48\ncard 64 48 "Search field"\n' if CALLS["chat"] == 1 else 'done "Noted the search field."\n'
        chunk = {"choices": [{"delta": {"content": text}}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        body = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode()
        self._send(body, "text/event-stream")


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
