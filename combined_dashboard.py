import socket, time, subprocess, webbrowser
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Timer

ROOT = Path(__file__).resolve().parent
children = []

def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False

def ensure(port, venv, script):
    if listening(port):
        print(f"Using existing dashboard on port {port}", flush=True)
        return

    exe = ROOT / venv / "Scripts" / "python.exe"
    source = ROOT / script

    if not exe.is_file() or not source.is_file():
        raise RuntimeError(f"Missing {exe} or {source}")

    code = "import webbrowser,runpy; webbrowser.open=lambda *a,**k: False; runpy.run_path(" + repr(script) + ",run_name='__main__')"

    p = subprocess.Popen([str(exe), "-c", code], cwd=str(ROOT))
    children.append(p)

    for _ in range(120):
        if listening(port):
            return
        if p.poll() is not None:
            raise RuntimeError(f"{script} stopped. See error above.")
        time.sleep(0.5)

    raise RuntimeError(f"{script} did not start on port {port}.")

HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>AWARE-Edge | AI Lab</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:16px system-ui;background:#eff5f4;color:#102d3a;height:100vh;display:flex;flex-direction:column}
header{background:#102d3a;color:white;padding:14px 24px;display:flex;align-items:center;gap:24px;flex-wrap:wrap}
h1{font-size:23px;margin:0}
nav{display:flex;gap:8px;flex-wrap:wrap}
button{font:inherit;font-weight:600;border:1px solid #72949b;color:white;background:transparent;padding:10px 16px;border-radius:8px;cursor:pointer}
button.active{background:#087e74;border-color:#087e74}
main{flex:1;min-height:0}
iframe{display:block;width:100%;height:100%;border:0}
iframe[hidden]{display:none}
</style>
</head>
<body>
<header>
<h1>AWARE-Edge AI Lab</h1>
<nav>
<button id="db" class="active" onclick="show('digit')">Digit Classification</button>
<button id="ob" onclick="show('object')">Object Classification</button>
</nav>
</header>

<main>
<iframe id="digit" title="Digit Classification" src="http://127.0.0.1:8001"></iframe>
<iframe id="object" title="Object Classification" src="http://127.0.0.1:8002" hidden></iframe>
</main>

<script>
function show(mode){
 document.getElementById('digit').hidden=mode!=='digit';
 document.getElementById('object').hidden=mode!=='object';
 document.getElementById('db').classList.toggle('active',mode==='digit');
 document.getElementById('ob').classList.toggle('active',mode==='object');
}
</script>
</body>
</html>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return

        data = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

if __name__ == "__main__":
    try:
        ensure(8001, ".venv", "upload_dashboard.py")
        ensure(8002, ".object_venv", "object_dashboard.py")

        with HTTPServer(("127.0.0.1",8003), Handler) as server:
            print("COMBINED AWARE-EDGE: http://127.0.0.1:8003", flush=True)
            Timer(1, lambda: webbrowser.open("http://127.0.0.1:8003")).start()
            server.serve_forever()

    except KeyboardInterrupt:
        pass

    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
