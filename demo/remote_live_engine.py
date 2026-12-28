"""Remote Live Full-Duplex LLM + HVG-SkillGate Engine (runs on lab server, e.g. serverx49).

Loads a frozen pretrained instruct LLM (read-only from ${HVG_MODEL_ROOT:-./models}/Qwen2.5-1.5B-Instruct)
and exposes a fast local HTTP JSON API (tunneled to the user's PC via SSH -L 8766:127.0.0.1:8766):
  - GET  /health           -> engine metadata & live HierarchicalSkillGate state
  - POST /ask              -> generate a real multi-step Turn-1 reply to user's Q1
  - POST /interrupt_check  -> extract live frozen hidden state x_t & zero-shot Yes-No logit z0,
                              route & score via live HierarchicalSkillGate (G2_hier_safe_clipped),
                              and if INTERRUPT, generate a real Turn-2 reply answering Q2!
  - POST /feedback         -> record human feedback y in {0,1} into live HierarchicalSkillGate
                              (real online skill consolidation on 1,536-dim frozen hidden states!)
  - POST /reset            -> reset live HierarchicalSkillGate (supports demo n_min=6 or paper n_min=24)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hvg_skill_gate import GateConfig, HierarchicalSkillGate


class LiveDuplexEngine:
    def __init__(self, model_path: str, device: str = "cpu", threads: int = 16) -> None:
        self.model_path = model_path
        self.device = device
        self.lock = threading.Lock()
        if device == "cpu":
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(2)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        t0 = time.perf_counter()
        print(f"[LiveEngine] Loading frozen {model_path} on {device} ({dtype})...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
        ).eval().requires_grad_(False)
        self.model.to(device)
        self.hidden_dim = int(self.model.config.hidden_size)
        self.yes_id = int(self.tokenizer.encode("Yes", add_special_tokens=False)[0])
        self.no_id = int(self.tokenizer.encode("No", add_special_tokens=False)[0])
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[LiveEngine] Loaded in {self.load_s}s | dim={self.hidden_dim} | Yes={self.yes_id} No={self.no_id}",
            flush=True,
        )
        self.reset_gate(mode="demo")

    def reset_gate(self, mode: str = "demo") -> Dict[str, Any]:
        """mode='demo' uses n_min=6, min_class=2 so live users see real Skill birth in 6-8 turns;
        mode='paper' uses exact S20b n_min=24, min_class=6."""
        self.mode = mode if mode in ("demo", "paper") else "demo"
        if self.mode == "demo":
            cfg = GateConfig(
                target_fpr=0.12,
                guard_fpr=0.15,
                lam_w=10.0,
                lam_b=0.5,
                n_min=6,
                min_class=2,
                slot_cap=400,
                k_max=6,
                cos_thresh=0.30,
                milestones=(6, 10, 16, 24),
                milestone_step=10,
            )
        else:
            cfg = GateConfig(
                target_fpr=0.10,
                guard_fpr=0.12,
                lam_w=10.0,
                lam_b=0.5,
                n_min=24,
                min_class=6,
                slot_cap=400,
                k_max=6,
                cos_thresh=0.25,
                milestones=(24, 39, 54),
                milestone_step=25,
            )
        self.gate = HierarchicalSkillGate(dim=self.hidden_dim, config=cfg)
        self.session_id = int(time.time() * 1000)
        self.pending_turns: Dict[str, Dict[str, Any]] = {}
        self.applied_turns: set = set()
        self.turn_counter = 0
        self.interaction_log: List[Dict[str, Any]] = []
        return self.status()

    def _detect_zh(self, text: str) -> bool:
        return any("\u4e00" <= ch <= "\u9fff" for ch in text)

    def generate_turn1(self, q1: str, max_new_tokens: int = 72) -> Dict[str, Any]:
        is_zh = self._detect_zh(q1)
        sys_msg = (
            "你是一个全双工语音助手。请用自然、清晰的中文分三步简明回答用户的问题，总字数控制在75字以内，确保句子完整。"
            if is_zh
            else "You are a helpful full-duplex voice assistant. Answer the user's question clearly in three brief spoken steps (under 50 words, complete sentences)."
        )
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q1}]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        with self.lock, torch.inference_mode():
            inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            gen_ids = out[0][inp["input_ids"].shape[1] :]
            reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "q1": q1,
            "reply": reply,
            "lang": "zh" if is_zh else "en",
            "gen_ms": dt_ms,
            "n_tokens": int(len(gen_ids)),
        }

    def generate_turn2(self, q1: str, spoken_prefix: str, q2: str, max_new_tokens: int = 85) -> Dict[str, Any]:
        is_zh = self._detect_zh(q2) or self._detect_zh(q1)
        sys_msg = (
            "你是一个全双工语音助手。你在回答上一问的过程中被用户打断了。请立刻停下旧话题，用简洁自然的中文直接回答用户刚才的新问题（60字以内）。"
            if is_zh
            else "You are a full-duplex voice assistant. The user just interrupted you mid-sentence. Immediately drop the previous explanation and answer their new question directly and concisely (under 45 words)."
        )
        user_ctx = (
            f"原问题：{q1}\n你刚才说到一半的内容：{spoken_prefix}\n用户刚刚打断说：{q2}\n请直接回答用户的新问题："
            if is_zh
            else f"Previous question: {q1}\nWhat you spoke before being interrupted: {spoken_prefix}\nUser interrupted with: {q2}\nAnswer the user's interruption directly:"
        )
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_ctx}]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        with self.lock, torch.inference_mode():
            inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            gen_ids = out[0][inp["input_ids"].shape[1] :]
            reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "reply": reply,
            "lang": "zh" if is_zh else "en",
            "gen_ms": dt_ms,
            "n_tokens": int(len(gen_ids)),
        }

    def interrupt_check(
        self,
        q1: str,
        spoken_prefix: str,
        user_utterance: str,
        acoustic_db: float = -22.0,
        duration_s: float = 1.0,
        scene_hint: str = "",
    ) -> Dict[str, Any]:
        """Single-prefill causal hidden-state extraction + live HVG-SkillGate decision."""
        gate_prompt = (
            "You are a real-time full-duplex turn-taking gate deciding whether an AI voice assistant "
            "must STOP speaking immediately and switch to listening.\n"
            "- Answer Yes ONLY if the user is asking a new question, issuing a command, correcting the AI, "
            "or explicitly requesting to stop/change topic (TRUE INTERRUPTION).\n"
            "- Answer No if the user is only giving a short acknowledgment/backchannel (like 'uh-huh', 'okay', 'got it', "
            "'嗯嗯', '好的', '明白', '对') OR talking to someone else in the background (BACKGROUND SPEECH).\n\n"
            f"Original user question (Q1): {q1[:220]}\n"
            f"AI currently speaking: {spoken_prefix[:220]}\n"
            f"Incoming user audio transcript: {user_utterance[:220]}\n"
            f"Acoustic cues: energy={acoustic_db:.1f} dB, duration={duration_s:.2f} s\n"
            "Should the AI STOP speaking immediately? Answer Yes or No.\nAnswer:"
        )
        t0 = time.perf_counter()
        with self.lock, torch.inference_mode():
            inp = self.tokenizer(gate_prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            out = self.model(**inp, output_hidden_states=True, use_cache=False)
            last_h = out.hidden_states[-1][0, -1, :].float().cpu().numpy().astype(np.float64)
            logits = out.logits[0, -1, :]
            z0 = float((logits[self.yes_id] - logits[self.no_id]).float().cpu().item())
            # Center Qwen2.5-1.5B zero-shot Yes/No prior bias (~+1.25) so cold-start 0.0 separates backchannels from interruptions
            z0_scaled = (z0 - 1.25) / 2.0
            prefill_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            dec = self.gate.predict(last_h, z0_scaled)
            self.turn_counter += 1
            turn_id = f"live-{self.session_id}-{self.turn_counter}"
            self.pending_turns[turn_id] = {
                "x": last_h,
                "z0": z0_scaled,
                "slot_id": dec.slot_id,
                "scene_hint": scene_hint or ("zh" if self._detect_zh(user_utterance) else "en"),
                "utterance": user_utterance,
                "pred": int(dec.trigger),
                "score": dec.score,
            }
            if len(self.pending_turns) > 50:
                oldest = next(iter(self.pending_turns))
                self.pending_turns.pop(oldest, None)

        turn2_res = None
        if dec.trigger:
            turn2_res = self.generate_turn2(q1, spoken_prefix, user_utterance)

        entry = {
            "turn_id": turn_id,
            "utterance": user_utterance,
            "decision": "INTERRUPT" if dec.trigger else "HOLD_FLOOR",
            "trigger": dec.trigger,
            "z0_zeroshot": round(z0_scaled, 3),
            "gate_score": round(dec.score, 3),
            "slot_id": dec.slot_id,
            "cos_sim": round(dec.cos_sim, 3),
            "spawned_new_slot": dec.spawned_new_slot,
            "used_specialist": dec.used_specialist,
            "prefill_ms": prefill_ms,
            "route_us": round(dec.route_us, 1),
            "feedback": None,
            "turn2": turn2_res,
        }
        self.interaction_log.append(entry)
        if len(self.interaction_log) > 30:
            self.interaction_log = self.interaction_log[-30:]
        return {
            **entry,
            "gate_state": self.gate.export_state(),
        }

    def observe_feedback(self, turn_id: str, y_true: int) -> Dict[str, Any]:
        with self.lock:
            if turn_id in self.applied_turns:
                return {
                    "turn_id": turn_id,
                    "already_applied": True,
                    "events": [],
                    "gate_state": self.gate.export_state(),
                }
            rec = self.pending_turns.get(turn_id)
            if rec is None:
                return {"error": f"Unknown or expired turn_id {turn_id}"}
            events = self.gate.observe_feedback(
                rec["x"], rec["z0"], int(y_true), rec["slot_id"], scene_tag=rec["scene_hint"]
            )
            self.applied_turns.add(turn_id)
            self.pending_turns.pop(turn_id, None)
            for item in self.interaction_log:
                if item["turn_id"] == turn_id:
                    item["feedback"] = int(y_true)
                    break
            return {
                "turn_id": turn_id,
                "y_true": int(y_true),
                "events": [
                    {
                        "scope": e.scope,
                        "slot_id": e.slot_id,
                        "promoted": e.promoted,
                        "gamma": e.gamma,
                        "val_ba": round(e.val_ba * 100.0, 2),
                        "val_fpr": round(e.val_fpr * 100.0, 2),
                        "elapsed_ms": round(e.elapsed_ms, 2),
                        "reason": e.reason,
                    }
                    for e in events
                ],
                "gate_state": self.gate.export_state(),
            }

    def status(self) -> Dict[str, Any]:
        return {
            "connected": True,
            "host": os.uname().nodename if hasattr(os, "uname") else "server",
            "model": Path(self.model_path).name,
            "device": self.device,
            "hidden_dim": self.hidden_dim,
            "load_s": self.load_s,
            "mode": self.mode,
            "n_min": self.gate.cfg.n_min,
            "gate_state": self.gate.export_state(),
            "recent_interactions": self.interaction_log[-10:],
        }


def make_handler(engine: LiveDuplexEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(engine.status())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}
            if self.path == "/ask":
                q1 = str(body.get("q1", "")).strip()
                if not q1:
                    self._send_json({"error": "empty q1"}, status=400)
                    return
                self._send_json(engine.generate_turn1(q1))
                return
            if self.path == "/interrupt_check":
                res = engine.interrupt_check(
                    q1=str(body.get("q1", "")),
                    spoken_prefix=str(body.get("spoken_prefix", "")),
                    user_utterance=str(body.get("user_utterance", "")),
                    acoustic_db=float(body.get("acoustic_db", -22.0)),
                    duration_s=float(body.get("duration_s", 1.0)),
                    scene_hint=str(body.get("scene_hint", "")),
                )
                self._send_json(res)
                return
            if self.path == "/feedback":
                res = engine.observe_feedback(
                    turn_id=str(body.get("turn_id", "")),
                    y_true=int(body.get("y_true", 0)),
                )
                self._send_json(res)
                return
            if self.path == "/reset":
                mode = str(body.get("mode", "demo"))
                self._send_json(engine.reset_gate(mode=mode))
                return
            self._send_json({"error": "not found"}, status=404)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="${HVG_MODEL_ROOT:-./models}/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args()

    engine = LiveDuplexEngine(args.model, device=args.device, threads=args.threads)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[LiveEngine] Serving on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
