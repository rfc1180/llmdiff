"""Local OpenAI-compatible mock HTTP server for testing llmdiff without live API calls."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional


class MockOpenAIServer:
    """Threaded mock OpenAI-compatible server supporting SSE streaming and JSON responses."""

    def __init__(
        self,
        responses: Optional[Dict[str, Dict[str, Any]]] = None,
        *,
        reject_stream_options: bool = False,
    ) -> None:
        self.responses: Dict[str, Dict[str, Any]] = responses or {}
        self.reject_stream_options = reject_stream_options
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> "MockOpenAIServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                payload = json.loads(raw_body.decode("utf-8"))
                model = str(payload.get("model", ""))
                started_at = time.perf_counter()

                with parent._lock:
                    parent.requests.append(
                        {
                            "path": self.path,
                            "headers": dict(self.headers.items()),
                            "payload": payload,
                            "started_at": started_at,
                        }
                    )

                if parent.reject_stream_options and "stream_options" in payload:
                    self._send_json(
                        400,
                        {"error": {"message": "Unknown parameter: stream_options"}},
                    )
                    return

                spec = parent.responses.get(model) or parent.responses.get("*") or {
                    "content": f"Echo from {model}",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                }

                status = int(spec.get("status", 200))
                if status != 200:
                    self._send_json(
                        status,
                        {"error": {"message": spec.get("error", f"Simulated error {status}")}},
                    )
                    return

                delay = float(spec.get("delay", 0.0))
                if delay > 0:
                    time.sleep(delay)

                content = str(spec.get("content", ""))
                p_tok = int(spec.get("prompt_tokens", 12))
                c_tok = int(spec.get("completion_tokens", 8))
                stream_requested = bool(payload.get("stream", False)) and not bool(
                    spec.get("force_non_stream", False)
                )

                if stream_requested:
                    self._send_sse(
                        model=model,
                        content=content,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        chunk_delay=float(spec.get("chunk_delay", 0.0)),
                    )
                else:
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": content},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": p_tok + c_tok,
                            },
                        },
                    )

            def _send_json(self, status: int, body: Dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send_sse(
                self,
                *,
                model: str,
                content: str,
                prompt_tokens: int,
                completion_tokens: int,
                chunk_delay: float,
            ) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                midpoint = max(1, len(content) // 2)
                parts = [content[:midpoint], content[midpoint:]] if len(content) > 1 else [content]
                for idx, part in enumerate(parts):
                    if idx > 0 and chunk_delay > 0:
                        time.sleep(chunk_delay)
                    event = {
                        "id": "chatcmpl-mock-stream",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": part},
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                final_event = {
                    "id": "chatcmpl-mock-stream",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
                self.wfile.write(f"data: {json.dumps(final_event)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "MockOpenAIServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()
