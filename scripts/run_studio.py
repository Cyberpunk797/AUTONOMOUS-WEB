"""Serve the local Studio workbench and its Python APIs. No frontend build required."""

import argparse
import json
import mimetypes
import sys
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.agent import studio_service
from ai.agent.graph import run_autonomous_task
from ai.agent.repair import review_code
from ai.agent.site_builder import build_site
from ai.defect.infer.predict import predict
from ai.rag.retriever import CodeRAGRetriever

_OPERATION_LOCK = threading.Lock()
_PREVIEWS = OrderedDict()
STATIC_FILES = {"/": "index.html", "/index.html": "index.html", "/styles.css": "styles.css",
                "/app.js": "app.js", "/favicon.svg": "favicon.svg",
                "/Autonomous_Web_Minecraft_Edition.html": "index.html"}
DOCS = {f"/docs/{name}": name for name in ("STUDIO_GUIDE.md", "UPGRADE_GUIDE.md", "UPGRADE_RESULTS.md")}


class AutonomousStudioHandler(BaseHTTPRequestHandler):
    """Same-origin JSON APIs. Executable reviews require explicit trusted input."""

    def log_message(self, format, *args):
        pass

    def _send(self, data, content_type="application/json; charset=utf-8", status=200, *,
              preview=False, download=None):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if preview:
            policy = "default-src 'none'; style-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'"
        else:
            policy = "default-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        self.send_header("Content-Security-Policy", policy)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload, status=200):
        self._send(payload, status=status)

    def _same_origin(self):
        allowed = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        return (not origin or origin in allowed) and host in {value.removeprefix("http://") for value in allowed}

    def do_OPTIONS(self):
        self._json({"error": "Cross-origin access is not enabled."}, 403)

    def do_GET(self):
        if not self._same_origin():
            self._json({"error": "Use the local Studio address."}, 403)
            return
        path = self.path.split("?", 1)[0]
        if path in STATIC_FILES or path in DOCS:
            file = ROOT / "ui" / STATIC_FILES[path] if path in STATIC_FILES else ROOT / DOCS[path]
            if not file.is_file():
                self._json({"error": "File not found"}, 404)
                return
            mime = mimetypes.guess_type(file.name)[0] or "text/plain"
            self._send(file.read_bytes(), mime + ("; charset=utf-8" if mime.startswith("text/") or file.suffix == ".js" else ""))
        elif path == "/api/status":
            self._json(studio_service.status())
        elif path == "/api/examples":
            self._json(studio_service.examples())
        elif path == "/api/evaluations":
            self._json(studio_service.evaluations())
        elif path.startswith("/site-preview/"):
            self._serve_site(path)
        else:
            self._json({"error": "Not found"}, 404)

    def _serve_site(self, path):
        site_id, _, filename = path.removeprefix("/site-preview/").partition("/")
        site = _PREVIEWS.get(site_id)
        if site and filename == "index.html":
            self._send(site.html.encode(), "text/html; charset=utf-8", preview=True)
        elif site and filename == "styles.css":
            self._send(site.css.encode(), "text/css; charset=utf-8", preview=True)
        elif site and filename == "site.zip":
            self._send(site.archive, "application/zip", download="website.zip")
        else:
            self._json({"error": "Preview unavailable. Build the site again."}, 404)

    def do_POST(self):
        acquired = False
        self.streaming = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Send a JSON body of at most 1 MiB.")
            raw_body = self.rfile.read(length)
            # Drain the bounded body before rejecting so Windows can deliver the
            # JSON error without resetting a socket that still has unread data.
            if not self._same_origin():
                self._json({"error": "Cross-origin requests are blocked."}, 403)
                return
            if self.headers.get_content_type() != "application/json":
                self._json({"error": "Send application/json."}, 415)
                return
            body = json.loads(raw_body.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            acquired = _OPERATION_LOCK.acquire(blocking=False)
            if not acquired:
                self._json({"error": "Another operation is running. Please wait for it to finish."}, 409)
                return
            self._dispatch(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The observer disconnected; the operation lock still releases.
        except (ValueError, TypeError, KeyError) as exc:
            self._operation_error(str(exc), 400)
        except Exception as exc:
            self._operation_error(f"Operation failed: {exc}", 500)
        finally:
            if acquired:
                _OPERATION_LOCK.release()

    def _event(self, event):
        if not self.streaming:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.streaming = True
            self.close_connection = True
        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def _operation_error(self, message, status):
        if self.streaming:
            self._event({"type": "error", "error": message})
        else:
            self._json({"error": message}, status)

    def _operation_result(self, result, stream):
        if stream:
            self._event({"type": "result", "result": result})
        else:
            self._json(result)

    def _dispatch(self, body):
        if self.path == "/api/build_site/stream":
            if self.headers.get("X-Autonomous-Web") != "studio":
                self._json({"error": "Use the Studio website builder."}, 403)
                return
            result = build_site(body.get("brief"), body.get("palette", "ink"), progress=self._event)
            site_id = uuid4().hex
            _PREVIEWS[site_id] = result["site"]
            if len(_PREVIEWS) > 12:
                _PREVIEWS.popitem(last=False)
            base = f"/site-preview/{site_id}"
            self._operation_result({
                "title": result["title"], "checks": result["checks"],
                "preview": f"{base}/index.html", "download": f"{base}/site.zip",
            }, stream=True)
        elif self.path == "/api/predict":
            self._json(predict(body.get("code", ""), mode=body.get("mode", "rules"), threshold=body.get("threshold", 0.5)))
        elif self.path in {"/api/review", "/api/review/stream"}:
            stream = self.path.endswith("/stream")
            if self.headers.get("X-Autonomous-Web") != "studio":
                self._json({"error": "Use the Studio review client."}, 403)
                return
            tests = body.get("tests", "") if body.get("execute_tests") is True else ""
            if tests and body.get("trusted_execution") is not True:
                raise ValueError("Confirm that you trust this code before executing acceptance tests locally.")
            self._operation_result(review_code(body.get("code", ""), test_code=tests,
                                   retry_on_detector=body.get("retry_on_detector", True) is True,
                                   caller_code=body.get("caller_code", ""),
                                   objective=body.get("objective", "Review C defects while preserving behavior"),
                                   repair=body.get("repair") is True,
                                   model=body.get("model", "qwen2.5-coder:7b"),
                                   max_attempts=body.get("max_attempts", 2),
                                   detector_mode=body.get("mode", "rules"),
                                   reference_key=body.get("reference_key") if body.get("repair") is True else None,
                                   progress=self._event if stream else None), stream)
        elif self.path in {"/api/run_scenario", "/api/run_scenario/stream"}:
            stream = self.path.endswith("/stream")
            key = body.get("task_key", "auth_query")
            if key not in {item["key"] for item in studio_service.examples()["examples"]}:
                raise ValueError("Choose an available teaching scenario.")
            self._operation_result(run_autonomous_task(task_key=key, detector_mode=body.get("mode", "rules"),
                                                       progress=self._event if stream else None), stream)
        elif self.path == "/api/rag":
            query = body.get("query", "")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Enter a knowledge query.")
            self._json({"query": query, "results": CodeRAGRetriever(use_neural=False, security_only=True).retrieve(query, top_k=4)})
        elif self.path in {"/api/architect", "/api/research", "/api/debug"}:
            # Preserve the older CLI/API modules without presenting templates as generation.
            from ai.agent.studio import debug_and_repair_code, generate_architecture, research_topic
            handlers = {"/api/architect": lambda: generate_architecture(body.get("prompt", "")),
                        "/api/research": lambda: research_topic(body.get("query", "")),
                        "/api/debug": lambda: debug_and_repair_code(body.get("code", ""), language=body.get("language", "auto"))}
            self._json(handlers[self.path]())
        else:
            self._json({"error": "Unknown API endpoint"}, 404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), AutonomousStudioHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Autonomous Web Studio 4\nLocal: {url}\nGraph: {studio_service.runtime_info()}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
