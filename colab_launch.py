"""
Launch Kaimono AI on Google Colab (Runtime -> T4 GPU).

  1. Starts the FastAPI backend: our fine-tuned model + voice (Whisper), translation (NLLB), camera (CLIP), SQLite.
  2. Opens a free public HTTPS tunnel to it (Gradio share, Cloudflare or localhost.run).
  3. Publishes the website to a free static Hugging Face Space that talks to that backend.  [HF_TOKEN]
  4. Deploys the same website to Vercel.                                                    [VERCEL_TOKEN, optional]
  5. Pushes this project to GitHub.                                                         [GITHUB_TOKEN, optional]
  6. Backs up searches + ratings to a private Hugging Face dataset every 10 minutes.        [HF_TOKEN]
Model choice: on a GPU <you>/rakuten-query-parser-7b-lora (4-bit 7B, after training/train_query_parser_7b.py), else the
3B models; on CPU always 3B. <you>/kaimono-clip-products is used for photos once train_image_clip.py uploaded it.

Secrets come from Colab Secrets (key icon, Notebook access ON) or environment variables.
Usage in Colab:
  !git clone https://github.com/<you>/rakuten-ai-concierge
  %cd rakuten-ai-concierge
  %run colab_launch.py
"""

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = os.environ.get("MODEL_ID", "")
SPACE_NAME = "rakuten-ai-concierge"
GITHUB_REPO = "rakuten-ai-concierge"
PORT = 8000
WORK = next((d for d in ("/content", "/kaggle/working") if os.path.isdir(d)), ROOT)
DB_PATH = os.path.join(WORK, "kaimono.db")
BACKEND_LOG = os.path.join(WORK, "backend.log")
TUNNEL_LOG = os.path.join(WORK, "tunnel.log")
TUNNEL_LOG2 = os.path.join(WORK, "tunnel2.log")


def secret(key):
    if os.environ.get(key, "").strip():       # pasted in the notebook's token cell
        return os.environ[key].strip()
    try:
        from google.colab import userdata
        value = userdata.get(key)
        if value:
            return value.strip()
    except Exception:
        pass
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(key)
        if value:
            return value.strip()
    except Exception:
        pass
    return os.environ.get(key, "").strip()


def get(url, timeout=10):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "kaimono"}), timeout=timeout) as r:
        return r.status, r.read()


def tail(path, n=25):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except OSError:
        return ""


# ----------------------------------------------------------------------------- 0. setup
for mod, pkg in (("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("multipart", "python-multipart"), ("langid", "langid"),
                 ("sentencepiece", "sentencepiece")):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
if not shutil.which("ffmpeg"):
    subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], capture_output=True)
try:                                   # Kaggle images can ship an older transformers; the backend needs 4.56+
    from importlib.metadata import version as _ver
    _tv = tuple(int(x) for x in re.findall(r"\d+", _ver("transformers"))[:2])
except Exception:
    _tv = (0, 0)
if _tv < (4, 56):
    print("Updating transformers...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.56"])
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except Exception:
    HAS_GPU = False
if HAS_GPU:                            # 7B runs in 4-bit with a LoRA adapter
    for mod, pkg in (("peft", "peft"), ("bitsandbytes", "bitsandbytes"), ("accelerate", "accelerate")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("Reading secrets (Colab: if a popup asks, tap Grant access. Kaggle: Add-ons -> Secrets, tick each one)...")

HF_TOKEN = secret("HF_TOKEN")
hf_user = None
CLIP_ID = os.environ.get("CLIP_ID", "")
try:
    from huggingface_hub import HfApi
    _api = HfApi(token=HF_TOKEN or None)
    hf_user = _api.whoami()["name"] if HF_TOKEN else None
    owner = hf_user or "Sanju1234567"

    def _exists(repo):
        try:
            _api.model_info(repo)
            return True
        except Exception:
            return False
    ml = f"{owner}/rakuten-query-parser-3b-multilingual"
    FALLBACK = ml if _exists(ml) else f"{owner}/rakuten-query-parser-3b"
    big = f"{owner}/rakuten-query-parser-7b-lora"
    HAS_7B = _exists(big)
    if not MODEL_ID:
        MODEL_ID = big if (HAS_GPU and HAS_7B) else FALLBACK
    if not CLIP_ID and _exists(f"{owner}/kaimono-clip-products"):
        CLIP_ID = f"{owner}/kaimono-clip-products"
except Exception as e:
    print("Hugging Face check skipped:", str(e)[:150])
MODEL_ID = MODEL_ID or "Sanju1234567/rakuten-query-parser-3b"
FALLBACK = globals().get("FALLBACK") or "Sanju1234567/rakuten-query-parser-3b"
HAS_7B = globals().get("HAS_7B", False)
print("Model:", MODEL_ID, "| GPU:", "yes" if HAS_GPU else "NO (7B needs a GPU, using 3B)",
      "| image model:", CLIP_ID or "CLIP (pretrained)")
subprocess.check_call([sys.executable, os.path.join(ROOT, "build_frontend.py")])
subprocess.run(["pkill", "-f", "uvicorn app:app"], capture_output=True)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], capture_output=True)
subprocess.run(["pkill", "-f", "nokey@localhost.run"], capture_output=True)
subprocess.run(["pkill", "-f", "frpc_linux"], capture_output=True)

# ----------------------------------------------------------------------------- 1. backend
env = dict(os.environ, MODEL_ID=MODEL_ID, FALLBACK_MODEL_ID=FALLBACK if FALLBACK != MODEL_ID else "", DB_PATH=DB_PATH,
           FRONTEND_DIR=os.path.join(ROOT, "frontend"), KAIMONO_EXTRAS="1")
if CLIP_ID:
    env["CLIP_ID"] = CLIP_ID
backend = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", str(PORT)],
                           cwd=os.path.join(ROOT, "backend"), env=env,
                           stdout=open(BACKEND_LOG, "w"), stderr=subprocess.STDOUT)
print("Loading the model (first time downloads 6-15 GB, 2-8 min)...")
t0, health = time.time(), None
while time.time() - t0 < 1200:
    if backend.poll() is not None:
        raise SystemExit("Backend stopped. Last log lines:\n" + tail(BACKEND_LOG))
    try:
        health = json.loads(get(f"http://127.0.0.1:{PORT}/api/health", 3)[1])
        break
    except Exception:
        time.sleep(5)
        if int(time.time() - t0) % 60 < 5:
            print(f"  still loading... {int(time.time() - t0)} s")
if not health:
    raise SystemExit("Backend did not start in 20 minutes. Log:\n" + tail(BACKEND_LOG))
print("Backend ready:", health["model"], "|", health["device"])
if health["device"] != "GPU":
    print("\n" + "!" * 64 + "\nWARNING: no GPU. The site answers at once with the quick parser; our 3B model confirms in 20-60 s.\n"
          "Fix: Runtime -> Change runtime type -> T4 GPU, then run again.\n"
          "If Colab says no GPU is available, your free GPU time is used up for now: try again later.\n" + "!" * 64 + "\n")

# ----------------------------------------------------------------------------- 2. public tunnel


def start_tunnel():
    """Gradio share tunnel first (works well on Colab), then Cloudflare quick tunnel, then localhost.run."""
    try:
        try:
            import gradio  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gradio==6.33.0"])
        import secrets
        from gradio.networking import setup_tunnel
        return setup_tunnel("127.0.0.1", PORT, secrets.token_urlsafe(32), None, None), "Gradio share"
    except Exception as e:
        print("  Gradio share tunnel failed:", str(e)[:150])
    cf = os.path.join(WORK, "cloudflared")
    if not os.path.exists(cf):
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
        os.chmod(cf, 0o755)
    for attempt in range(2):
        proc = subprocess.Popen([cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                                stdout=open(TUNNEL_LOG, "w"), stderr=subprocess.STDOUT)
        for _ in range(45):
            log = tail(TUNNEL_LOG, 200)
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", log)
            if m:
                return m.group(0), "Cloudflare"
            if proc.poll() is not None or "status 429" in log or "provisioning failed" in log:
                break
            time.sleep(1)
        proc.kill()
        print(f"  Cloudflare tunnel busy (try {attempt + 1}/2)")
        if attempt < 1:
            time.sleep(10)
    print("  Trying localhost.run instead...")
    if not shutil.which("ssh"):
        subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], capture_output=True)
    proc = subprocess.Popen(["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=30",
                             "-o", "ExitOnForwardFailure=yes", "-R", f"80:127.0.0.1:{PORT}", "nokey@localhost.run"],
                            stdin=subprocess.DEVNULL, stdout=open(TUNNEL_LOG2, "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        m = re.search(r"(?<![a-z0-9.-])([a-z0-9]+(?:\.app)?\.lhr\.life)", tail(TUNNEL_LOG2, 200))
        if m:
            return "https://" + m.group(1), "localhost.run"
        if proc.poll() is not None:
            break
        time.sleep(1)
    proc.kill()
    raise SystemExit("No public tunnel could start. Wait 10 minutes and run again.\nCloudflare log:\n" + tail(TUNNEL_LOG, 8)
                     + "\nlocalhost.run log:\n" + tail(TUNNEL_LOG2, 8))


backend_url, tunnel_name = start_tunnel()
for _ in range(30):                      # the new hostname can take a few seconds to resolve
    try:
        if get(backend_url + "/api/health", 8)[0] == 200:
            break
    except Exception:
        time.sleep(2)
print(f"Backend public URL ({tunnel_name}):", backend_url)

# ----------------------------------------------------------------------------- 3. website on a free static Space
site_url, space_page = backend_url, None
if HF_TOKEN:
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOKEN)
        space_id = f"{hf_user}/{SPACE_NAME}"
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(ROOT, "frontend", "index.html"), encoding="utf-8") as f:
                page = f.read()
            with open(os.path.join(d, "index.html"), "w", encoding="utf-8") as f:
                f.write(page)
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump({"backend": backend_url, "model_label": health.get("model_label", ""), "updated": int(time.time())}, f)
            with open(os.path.join(d, "README.md"), "w") as f:
                f.write("---\ntitle: Kaimono AI\nemoji: 🛍️\ncolorFrom: red\ncolorTo: pink\nsdk: static\napp_file: index.html\n"
                        "pinned: false\nshort_description: Shop Rakuten Ichiba in your own language\n---\n\n"
                        "Kaimono AI: an AI shopping concierge for Rakuten Ichiba (unofficial demo).\n")
            api.create_repo(space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
            api.upload_folder(repo_id=space_id, repo_type="space", folder_path=d, delete_patterns="*",
                              commit_message="Kaimono AI website + current backend URL")
        site_url = f"https://{space_id.lower().replace('/', '-')}.static.hf.space"
        space_page = f"https://huggingface.co/spaces/{space_id}"
    except Exception as e:
        print("Website publish skipped:", str(e)[:300])
else:
    print("No HF_TOKEN: the website is only at the backend URL.")

# ----------------------------------------------------------------------------- 4. Vercel
VERCEL_TOKEN = secret("VERCEL_TOKEN")
vercel_url = None


def node_ok():
    try:
        out = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
        return int(out.lstrip("v").split(".")[0]) >= 18
    except Exception:
        return False


if VERCEL_TOKEN:
    try:
        if not node_ok():
            print("Installing Node.js 20 for the Vercel CLI...")
            tarball = os.path.join(WORK, "node.tar.xz")
            urllib.request.urlretrieve("https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz", tarball)
            subprocess.check_call(["tar", "-xJf", tarball, "-C", WORK])
            os.environ["PATH"] = os.path.join(WORK, "node-v20.18.1-linux-x64", "bin") + os.pathsep + os.environ["PATH"]
        vdir = os.path.join(WORK, "kaimono-ai")              # folder name = Vercel project name
        os.makedirs(vdir, exist_ok=True)
        shutil.copy(os.path.join(ROOT, "frontend", "index.html"), os.path.join(vdir, "index.html"))
        with open(os.path.join(vdir, "config.json"), "w") as f:
            json.dump({"backend": backend_url, "model_label": health.get("model_label", ""), "updated": int(time.time())}, f)
        with open(os.path.join(vdir, "vercel.json"), "w") as f:
            json.dump({"headers": [{"source": "/config.json", "headers": [{"key": "Cache-Control", "value": "no-store"}]}]}, f)
        print("Deploying the website to Vercel...")
        run = subprocess.run(["npx", "--yes", "vercel@latest", "deploy", "--prod", "--yes", f"--token={VERCEL_TOKEN}"],
                             cwd=vdir, capture_output=True, text=True, timeout=900)
        log = (run.stdout + "\n" + run.stderr).replace(VERCEL_TOKEN, "***")
        alias = re.search(r"Aliased:\s*(https://[a-z0-9.-]+\.vercel\.app)", log)
        urls = sorted(set(re.findall(r"https://[a-z0-9.-]+\.vercel\.app", log)), key=len)
        vercel_url = alias.group(1) if alias else (urls[0] if urls else None)
        if run.returncode != 0 or not vercel_url:
            print("Vercel deploy problem:", log[-600:])
        else:
            site_url = vercel_url
    except Exception as e:
        print("Vercel step skipped:", str(e).replace(VERCEL_TOKEN, "***")[:300])

# ----------------------------------------------------------------------------- 5. GitHub
GITHUB_TOKEN = secret("GITHUB_TOKEN")
github_url = None


def gh(method, path, body=None):
    req = urllib.request.Request("https://api.github.com" + path, method=method,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github+json",
                                          "User-Agent": "kaimono"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {}


if GITHUB_TOKEN:
    try:
        code, me = gh("GET", "/user")
        if code != 200:
            raise RuntimeError(f"GitHub token rejected ({code})")
        login = me["login"]
        code, _ = gh("POST", "/user/repos", {"name": GITHUB_REPO, "private": False, "homepage": site_url,
                                             "description": "AI shopping concierge for Rakuten Ichiba: fine-tuned 3B LLM + FastAPI + SQLite + 3D website"})
        if code not in (201, 422):
            raise RuntimeError(f"could not create the repo ({code})")
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "repo")
            if os.path.isdir(os.path.join(ROOT, ".git")):
                subprocess.check_call(["git", "clone", "-q", "--no-hardlinks", ROOT, src])
            else:
                subprocess.check_call(["cp", "-r", ROOT, src])
            readme = os.path.join(src, "README.md")
            with open(readme, encoding="utf-8") as f:
                txt = f.read().replace("https://github.com/sanju-aiml/rakuten-ai-concierge", f"https://github.com/{login}/{GITHUB_REPO}")
            if site_url.endswith((".static.hf.space", ".vercel.app")):
                txt = txt.replace("https://sanju1234567-rakuten-ai-concierge.static.hf.space", site_url)
            with open(readme, "w", encoding="utf-8") as f:
                f.write(txt)
            for junk in ("__pycache__", ".ipynb_checkpoints"):
                subprocess.run(f"find {src} -name {junk} -type d -prune -exec rm -rf {{}} +", shell=True)
            git = ["git", "-C", src, "-c", f"user.name={login}", "-c", f"user.email={login}@users.noreply.github.com"]
            if not os.path.isdir(os.path.join(src, ".git")):
                subprocess.check_call(git + ["init", "-q", "-b", "main"])
            subprocess.check_call(git + ["add", "-A"])
            subprocess.run(git + ["commit", "-q", "-m", "Kaimono AI: fine-tuned 3B model, FastAPI backend, SQLite, 3D website"], capture_output=True)
            push = subprocess.run(git + ["push", f"https://x-access-token:{GITHUB_TOKEN}@github.com/{login}/{GITHUB_REPO}.git", "HEAD:main"],
                                  capture_output=True, text=True)
            if push.returncode == 0:
                github_url = f"https://github.com/{login}/{GITHUB_REPO}"
            else:
                print("GitHub push refused (the repo may already have other commits):",
                      (push.stderr or "").replace(GITHUB_TOKEN, "***")[-300:])
    except Exception as e:
        print("GitHub step skipped:", str(e).replace(GITHUB_TOKEN, "***")[:300])

# ----------------------------------------------------------------------------- 6. backup of searches + ratings


def backup_loop():
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    repo = f"{hf_user}/kaimono-feedback"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    while True:
        time.sleep(600)
        try:
            con = sqlite3.connect(DB_PATH)
            rows = con.execute("""SELECT s.id, s.ts, s.text, s.params, s.parser, s.ms, f.correct, f.note
                                  FROM searches s LEFT JOIN feedback f ON f.search_id = s.id ORDER BY s.id""").fetchall()
            con.close()
            path = os.path.join(WORK, "searches_feedback.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(dict(zip(["id", "ts", "text", "params", "parser", "ms", "correct", "note"], r)),
                                       ensure_ascii=False) + "\n")
            api.upload_file(path_or_fileobj=path, path_in_repo=f"sessions/{int(t0)}.jsonl", repo_id=repo, repo_type="dataset")
        except Exception as e:
            print("backup failed:", str(e)[:200])


if HF_TOKEN and hf_user:
    threading.Thread(target=backup_loop, daemon=True).start()

# ----------------------------------------------------------------------------- done
print("Waiting for voice, translation and camera models (they load after the main model)...")
features = {}
for _ in range(120):
    try:
        h = json.loads(get(f"http://127.0.0.1:{PORT}/api/health", 5)[1])
        features, errors = h.get("features", {}), h.get("errors", {})
        if all(features.get(k) or k in errors for k in ("translate", "voice", "vision")):
            break
    except Exception:
        errors = {}
    time.sleep(5)
try:
    models = json.loads(get(f"http://127.0.0.1:{PORT}/api/health", 5)[1]).get("models", {})
except Exception:
    models = {}
print(f"  Shopping model: {health['model']} ({health.get('model_label') or '?'}, {health['device']})")
for k, label in (("voice", "Voice input"), ("translate", "25 languages"), ("vision", "Camera, photos and logos")):
    state = f"ready ({models.get(k, '')})" if features.get(k) else "not ready: " + str(errors.get(k, "still loading"))
    print(f"  {label}: {state}")

print("\n" + "=" * 64)
print("WEBSITE (open this, record your demo):", site_url)
if vercel_url and space_page:
    print("Also on Hugging Face:", f"https://{hf_user.lower()}-{SPACE_NAME}.static.hf.space")
if space_page:
    print("Hugging Face page:", space_page)
print("Backend API:", backend_url)
if github_url:
    print("GitHub:", github_url)
print("=" * 64)
print("Keep this Colab tab open: the AI model runs here. When Colab stops, the website still opens and works in demo mode.")
if HAS_GPU and not HAS_7B:
    print("\nNext: train the 7B model (about 2 h on a T4):  %run " + os.path.join(ROOT, "training", "train_query_parser_7b.py"))
    print("Then Run all again: the website switches to the 7B model by itself.")
elif not HAS_GPU:
    print("\nNo GPU here, so the 3B model is running. On a GPU (Kaggle GPU T4 x2 or Colab T4) the 7B model is used.")
