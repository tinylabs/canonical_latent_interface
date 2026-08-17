"""Local web UI for evaluating selectable calculator frontends."""
from __future__ import annotations

import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "latent_abi_experiment"))
import experiment as base
from abi_framework.arithmetic import CanonicalGRU

OPS = {"+": 1, "-": 2, "*": 3}
OP_SYMBOLS = {1: "+", 2: "-", 3: "*"}


def parse_expression(text: str):
    if not re.fullmatch(r"\s*\d+(?:\s*[+*-]\s*\d+){2,5}\s*", text):
        raise ValueError("use 2–5 operations, for example: 1 + 2 * 3")
    parts = re.findall(r"\d+|[+*-]", text)
    numbers = [int(x) for x in parts[::2]]
    symbols = parts[1::2]
    if any(n > 15 for n in numbers):
        raise ValueError("all numbers must be between 0 and 15")
    value = numbers[0]
    ops = []
    for symbol, number in zip(symbols, numbers[1:]):
        op = OPS[symbol]
        ops.append((op, number))
        value = {1: value + number, 2: value - number, 3: value * number}[op] % 16
    return numbers[0], ops, value


def load_frontend(path: Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model_info = ck["model"]
    vocab = model_info.get("vocab")
    if not isinstance(vocab, dict):
        raise ValueError(f"{path}: checkpoint has no calculator vocabulary")
    model = base.LanguageFrontend(len(vocab), model_info["max_seq_len"], model_info["n_slots"], 256, d_model=model_info["d_model"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, vocab, model_info


class CalculatorApp:
    def __init__(self, args):
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        abi_ck = torch.load(args.abi, map_location="cpu", weights_only=True)
        self.abi = base.FrozenABI(256, 16, 6).to(self.device)
        self.abi.load_state_dict(abi_ck["abi"])
        self.abi.eval()
        self.reasoner = CanonicalGRU(256).to(self.device)
        self.reasoner.load_state_dict(torch.load(args.reasoner, map_location="cpu", weights_only=True)["state_dict"])
        self.reasoner.eval()
        self.head = base.RendererHead(256, 16).to(self.device)
        self.head.load_state_dict(torch.load(args.head, map_location="cpu", weights_only=True)["state_dict"])
        self.head.eval()
        self.frontends = {}
        for spec in args.frontend:
            name, path = spec.split("=", 1)
            self.frontends[name] = (load_frontend(Path(path), self.device), str(Path(path)))

    def predict(self, name, text):
        if name not in self.frontends:
            raise ValueError("unknown frontend")
        start, ops, expected = parse_expression(text)
        (frontend, vocab, info), path = self.frontends[name]
        symbols = [str(start)]
        for op, number in ops:
            symbols += [OP_SYMBOLS[op], str(number)]
        ids = [vocab.get(token, vocab.get("<unk>", 1)) for token in symbols]
        max_len = info["max_seq_len"]
        if len(ids) > max_len:
            raise ValueError("expression is longer than this frontend supports")
        tokens = torch.tensor([ids + [vocab["<pad>"]] * (max_len - len(ids))], device=self.device)
        mask = torch.tensor([[False] * len(ids) + [True] * (max_len - len(ids))], device=self.device)
        op_ids = [base.SET_OP] + [op for op, _ in ops] + [base.PAD_OP] * (5 - len(ops))
        value_ids = [start] + [number for _, number in ops] + [0] * (5 - len(ops))
        with torch.no_grad():
            slots = frontend(tokens, mask)
            target = self.abi.program(torch.tensor([op_ids], device=self.device), torch.tensor([value_ids], device=self.device))
            state = self.reasoner(slots)
            probabilities = self.head(state).float().softmax(-1)[0]
            prediction = int(probabilities.argmax())
            abi_prob = float(self.abi.decode_answer_logits(state).float().softmax(-1)[0, prediction])
            cosine = float((slots.float() * target).sum(-1).mean())
        return {"frontend": name, "path": path, "expression": text, "semantics": "strict left-to-right", "model_answer": prediction, "validated_answer": expected, "status": "OK" if prediction == expected else "MISMATCH", "head_confidence": float(probabilities[prediction]), "abi_confidence": abi_prob, "abi_cosine": cosine}


HTML = """<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'><title>Latent ABI Calculator</title>
<style>body{font:16px system-ui;max-width:700px;margin:40px auto;padding:0 18px;background:#f7f7f8}main{background:white;padding:24px;border-radius:12px;box-shadow:0 2px 12px #0001}input,select,button{font:inherit;padding:10px;margin:5px 0;width:100%;box-sizing:border-box}button{cursor:pointer;background:#222;color:white;border:0;border-radius:6px}pre{white-space:pre-wrap;background:#f0f0f0;padding:12px;border-radius:6px}</style>
<main><h1>Latent ABI Calculator</h1><p>Evaluation is strictly left-to-right. Example: <code>1 + 2 * 3</code> → <b>9</b>.</p><label>Frontend<select id=f></select></label><label>Expression<input id=e value='1 + 2 * 3'></label><button onclick=run()>Evaluate</button><pre id=o></pre></main>
<script>async function init(){let x=await fetch('/frontends').then(r=>r.json());f.innerHTML=x.map(n=>`<option>${n}</option>`).join('')}async function run(){o.textContent='Evaluating…';let x=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({frontend:f.value,text:e.value})});o.textContent=JSON.stringify(await x.json(),null,2)}init()</script>"""


def serve(app, host, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(status); self.send_header("Content-Type", content_type); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path == "/": self.send(200, HTML, "text/html; charset=utf-8")
            elif self.path == "/frontends": self.send(200, json.dumps(sorted(app.frontends)))
            else: self.send(404, json.dumps({"error":"not found"}))
        def do_POST(self):
            if self.path != "/predict": self.send(404, json.dumps({"error":"not found"})); return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self.send(200, json.dumps(app.predict(payload["frontend"], payload["text"])))
            except Exception as exc: self.send(400, json.dumps({"error": str(exc)}))
        def log_message(self, *_): pass
    print(f"Open http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--abi", type=Path, default=Path("abi_framework/runs/abi256.pt")); p.add_argument("--reasoner", type=Path, default=Path("abi_framework/runs/reasoner256_seed67017.pt")); p.add_argument("--head", type=Path, default=Path("abi_framework/runs/head256_seed57007/h_new.pt")); p.add_argument("--frontend", action="append", required=True, help="name=calculator_frontend_checkpoint.pt (repeatable)"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8765); p.add_argument("--device", default="cuda"); args = p.parse_args(); serve(CalculatorApp(args), args.host, args.port)
if __name__ == "__main__": main()
