"""A small local web page for masis-dub: pick a video, pick a language, get the dubbed video back.

  masis-dub-web         # opens http://127.0.0.1:8790 in your browser

Everything runs on this machine, exactly like the `masis-dub` command. Uploaded videos and results are kept in
~/.masis-dub/web/<job>/ until you delete them.
"""
import argparse, json, os, re, secrets, shutil, subprocess, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

from .util import cpu_only, home

ROOT = os.path.join(home(), "web")
jobs = {}           # id -> {"name", "lang", "state", "log": [...], "out", "proc"}
lock = threading.Lock()
queue = []          # dubs run one at a time: the GPU only fits one

LANGS = [("es", "Spanish"), ("fr", "French"), ("de", "German"), ("it", "Italian"), ("pt", "Portuguese"),
         ("en", "English"), ("ja", "Japanese"), ("ko", "Korean"), ("zh", "Chinese"), ("hi", "Hindi"), ("ar", "Arabic"),
         ("ru", "Russian"), ("tr", "Turkish"), ("nl", "Dutch"), ("pl", "Polish"), ("uk", "Ukrainian"),
         ("hy", "Armenian"), ("vi", "Vietnamese"), ("id", "Indonesian"), ("th", "Thai"), ("sv", "Swedish"),
         ("el", "Greek"), ("he", "Hebrew"), ("fa", "Persian")]

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>masis-dub</title><style>
body{font:15px/1.5 system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 20px;color:#222}
h1{font-size:22px;margin:0 0 4px}p.sub{color:#666;margin:0 0 24px}
form{display:grid;gap:12px;padding:18px;border:1px solid #ddd;border-radius:10px}
label{display:grid;gap:4px;font-weight:600;font-size:13px}
input,select,button{font:inherit;padding:8px 10px;border:1px solid #bbb;border-radius:6px}
button{background:#222;color:#fff;border-color:#222;cursor:pointer}button:disabled{opacity:.5}
.job{margin-top:16px;padding:14px;border:1px solid #ddd;border-radius:10px}
.job b{display:block}.job small{color:#666}
pre{background:#f5f5f5;padding:10px;border-radius:6px;max-height:180px;overflow:auto;font-size:12px;white-space:pre-wrap}
.bar{height:6px;background:#eee;border-radius:3px;overflow:hidden;margin:8px 0}.bar i{display:block;height:100%;background:#222}
</style></head><body>
<h1>masis-dub</h1><p class="sub">Dub a video into another language, in the original voices, on this computer.</p>
<form id="f">
  <label>Video<input type="file" id="file" accept="video/*,.mkv" required></label>
  <label>Dub into<select id="lang">%LANGS%</select></label>
  <label>Translate with<select id="tr"><option value="auto">Automatic (whatever is set up)</option>
    <option value="api">Claude (API key)</option><option value="claude-code">Claude Code (claude)</option>
    <option value="openai">OpenAI (API key)</option><option value="local">Local model (Ollama, LM Studio, ...)</option></select></label>
  <label>Wording style (optional)<input id="style" placeholder="e.g. simple words for small kids"></label>
  <label style="display:flex;gap:8px;align-items:center;font-weight:400"><input type="checkbox" id="cpu"%CPU%>Use the CPU only (slower; for older or small graphics cards)</label>
  <button id="go">Dub video</button>
  <div class="bar" id="up" hidden><i></i></div>
</form>
<div id="jobs"></div>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('#f').onsubmit=e=>{
  e.preventDefault();
  const f=$('#file').files[0]; if(!f)return;
  const q=new URLSearchParams({name:f.name,lang:$('#lang').value,style:$('#style').value,tr:$('#tr').value,cpu:$('#cpu').checked?'1':''});
  const x=new XMLHttpRequest(); x.open('POST','/jobs?'+q);
  $('#go').disabled=true; $('#up').hidden=false;
  x.upload.onprogress=e=>{if(e.lengthComputable)$('#up i').style.width=(e.loaded/e.total*100)+'%'};
  x.onloadend=()=>{$('#go').disabled=false;$('#up').hidden=true;$('#f').reset();if(x.status>=300)alert(x.responseText||'Upload failed');load()};
  x.send(f);
};
async function load(){
  const js=await fetch('/jobs').then(r=>r.json());
  $('#jobs').innerHTML=js.map(j=>`<div class="job"><b>${esc(j.name)} &rarr; ${esc(j.lang)}</b>
    <small>${esc(j.state)}${j.state==='done'?` &middot; <a href="/jobs/${j.id}/result">Download the dubbed video</a>`:''}</small>
    ${j.log.length?`<pre>${esc(j.log.join('\\n'))}</pre>`:''}</div>`).join('');
  if(js.some(j=>j.state==='waiting'||j.state==='dubbing'))setTimeout(load,2000);
}
load();
</script></body></html>"""


def runner():
    while True:
        with lock:
            jid = next((j for j in queue if jobs[j]["state"] == "waiting"), None)
        if not jid:
            time.sleep(1)
            continue
        j = jobs[jid]
        d = os.path.join(ROOT, jid)
        src = os.path.join(d, j["name"])
        stem, ext = os.path.splitext(j["name"])
        out = os.path.join(d, f"{stem}.{j['lang']}{ext if ext.lower() in ('.mkv', '.mp4', '.mov') else '.mp4'}")
        cmd = [sys.executable, "-u", "-m", "masis_dub.cli", src, "--lang", j["lang"], "--out", out]
        if j.get("style"):
            cmd += ["--style", j["style"]]
        if j.get("tr") and j["tr"] != "auto":
            cmd += ["--translator", j["tr"]]
        if j.get("cpu"):
            cmd += ["--cpu"]
        j["state"] = "dubbing"
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
        for line in p.stdout:
            line = line.rstrip()
            if line.startswith("[") or "rror" in line:
                j["log"] = (j["log"] + [line])[-40:]
        p.wait()
        j["state"] = "done" if p.returncode == 0 and os.path.exists(out) else "failed"
        j["out"] = out
        with lock:
            queue.remove(jid)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            opts = "".join(f'<option value="{c}">{n}</option>' for c, n in LANGS)
            return self.send(200, PAGE.replace("%LANGS%", opts).replace("%CPU%", " checked" if cpu_only() else ""), "text/html; charset=utf-8")
        if path == "/jobs":
            return self.send(200, [{"id": k, **{x: v[x] for x in ("name", "lang", "state", "log")}}
                                   for k, v in reversed(list(jobs.items()))])
        m = re.fullmatch(r"/jobs/([a-f0-9]+)/result", path)
        if m and m[1] in jobs and jobs[m[1]]["state"] == "done":
            out = jobs[m[1]]["out"]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.path.getsize(out)))
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(os.path.basename(out))}")
            self.end_headers()
            with open(out, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return
        self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/jobs":
            return self.send(404, {"error": "not found"})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        name = os.path.basename(q.get("name") or "video.mp4").replace("/", "_") or "video.mp4"
        lang = q.get("lang", "")
        if not re.fullmatch(r"[a-z]{2,3}", lang):
            return self.send(400, "Pick a language.", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return self.send(400, "No video.", "text/plain")
        jid = secrets.token_hex(4)
        d = os.path.join(ROOT, jid)
        os.makedirs(d)
        with open(os.path.join(d, name), "wb") as f:
            left = n
            while left:
                b = self.rfile.read(min(left, 1 << 20))
                if not b:
                    break
                f.write(b)
                left -= len(b)
        jobs[jid] = {"name": name, "lang": lang, "style": (q.get("style") or "")[:300],
                     "tr": q.get("tr") if q.get("tr") in ("auto", "api", "claude-code", "openai", "local") else "auto",
                     "cpu": q.get("cpu") == "1", "state": "waiting", "log": []}
        with lock:
            queue.append(jid)
        self.send(201, {"id": jid})


def main():
    p = argparse.ArgumentParser(description="masis-dub in your browser (runs on this machine)")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--no-browser", action="store_true", help="don't open the page")
    a = p.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    threading.Thread(target=runner, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"masis-dub web: {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
