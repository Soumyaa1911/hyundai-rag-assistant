import os, re, uuid, json, sqlite3, urllib.request, urllib.error, datetime as dt
import bcrypt, jwt
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

DB = os.getenv("DB_PATH", "data/app.db"); UP = os.getenv("UPLOAD_DIR", "data/uploads")
SECRET = os.getenv("JWT_SECRET") or (_ for _ in ()).throw(RuntimeError("Set JWT_SECRET"))
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
os.makedirs(UP, exist_ok=True); os.makedirs(os.path.dirname(DB) or ".", exist_ok=True)
MODELS = ["Alcazar", "Creta", "i20", "Aura", "Venue", "Verna", "Exter", "Tucson", "Grand i10 Nios", "Ioniq 5"]

def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c
with db() as c:
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw BLOB NOT NULL, created TEXT);
    CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, name TEXT, path TEXT, model TEXT, uploaded TEXT,
        status TEXT, pages INTEGER DEFAULT 0, error TEXT, owner INTEGER);
    CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc_id INTEGER, page INTEGER, text TEXT);""")

app = FastAPI(title="Hyundai Assistant")
bearer = HTTPBearer(auto_error=False)
now = lambda: dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"

# ---------- auth ----------
class Cred(BaseModel): email: str; password: str
def token(uid): return jwt.encode({"sub": str(uid), "exp": dt.datetime.utcnow() + dt.timedelta(hours=12)}, SECRET, "HS256")
def user(cr: HTTPAuthorizationCredentials = Depends(bearer)):
    try: uid = int(jwt.decode(cr.credentials, SECRET, ["HS256"])["sub"])
    except Exception: raise HTTPException(401, "Not authenticated")
    with db() as c: u = c.execute("SELECT id,email FROM users WHERE id=?", (uid,)).fetchone()
    if not u: raise HTTPException(401, "Not authenticated")
    return dict(u)

@app.post("/api/register")
def register(b: Cred):
    e = b.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e): raise HTTPException(400, "Invalid email")
    if len(b.password) < 8: raise HTTPException(400, "Password must be at least 8 characters")
    try:
        with db() as c:
            cur = c.execute("INSERT INTO users(email,pw,created) VALUES(?,?,?)", (e, bcrypt.hashpw(b.password.encode(), bcrypt.gensalt()), now()))
    except sqlite3.IntegrityError: raise HTTPException(409, "Email already registered")
    return {"token": token(cur.lastrowid), "email": e}

@app.post("/api/login")
def login(b: Cred):
    with db() as c: u = c.execute("SELECT * FROM users WHERE email=?", (b.email.strip().lower(),)).fetchone()
    if not u or not bcrypt.checkpw(b.password.encode(), u["pw"]): raise HTTPException(401, "Invalid email or password")
    return {"token": token(u["id"]), "email": u["email"]}

@app.get("/api/me")
def me(u=Depends(user)): return u

# ---------- documents + indexing ----------
_idx = None
def detect_model(name, text):
    best, score = "Unknown", 0
    for m in MODELS:
        pat = re.compile(r"\b" + re.escape(m) + r"\b", re.I)
        s = 8 * len(pat.findall(name)) + len(pat.findall(text))
        if s > score: best, score = m, s
    return best

def process(doc_id, path, name):
    try:
        pages = [(i + 1, re.sub(r"[ \t]+", " ", p.extract_text() or "").strip()) for i, p in enumerate(PdfReader(path).pages)]
        rows = []
        for pg, t in pages:
            for s in range(0, len(t), 850):
                ch = t[max(0, s - 150): s + 850].strip()
                if len(ch) > 40: rows.append((doc_id, pg, ch))
        if not rows: raise ValueError("No extractable text (scanned PDF?)")
        model = detect_model(name, " ".join(t for _, t in pages[:5]))
        with db() as c:
            c.executemany("INSERT INTO chunks(doc_id,page,text) VALUES(?,?,?)", rows)
            c.execute("UPDATE documents SET status='ready',model=?,pages=? WHERE id=?", (model, len(pages), doc_id))
    except Exception as e:
        with db() as c: c.execute("UPDATE documents SET status='failed',error=? WHERE id=?", (str(e)[:200], doc_id))
    global _idx; _idx = None

@app.get("/api/documents")
def docs(u=Depends(user)):
    with db() as c: return [dict(r) for r in c.execute("SELECT id,name,model,uploaded,status,pages,error FROM documents ORDER BY id DESC")]

@app.post("/api/documents")
async def upload(bg: BackgroundTasks, file: UploadFile = File(...), u=Depends(user)):
    data = await file.read()
    if not (file.filename or "").lower().endswith(".pdf") or data[:5] != b"%PDF-": raise HTTPException(400, "Only PDF files are accepted")
    if len(data) > 50_000_000: raise HTTPException(413, "File too large (50 MB max)")
    path = os.path.join(UP, uuid.uuid4().hex + ".pdf"); open(path, "wb").write(data)
    with db() as c:
        cur = c.execute("INSERT INTO documents(name,path,model,uploaded,status,owner) VALUES(?,?,?,?,?,?)", (file.filename, path, "Detecting…", now(), "processing", u["id"]))
    bg.add_task(process, cur.lastrowid, path, file.filename)
    return {"id": cur.lastrowid}

class ModelBody(BaseModel): model: str
@app.patch("/api/documents/{i}")
def set_model(i: int, b: ModelBody, u=Depends(user)):
    with db() as c: c.execute("UPDATE documents SET model=? WHERE id=?", (b.model.strip()[:40], i))
    global _idx; _idx = None; return {"ok": True}

@app.delete("/api/documents/{i}")
def delete(i: int, u=Depends(user)):
    with db() as c:
        d = c.execute("SELECT path FROM documents WHERE id=?", (i,)).fetchone()
        if not d: raise HTTPException(404, "Not found")
        c.execute("DELETE FROM chunks WHERE doc_id=?", (i,)); c.execute("DELETE FROM documents WHERE id=?", (i,))
    try: os.remove(d["path"])
    except OSError: pass
    global _idx; _idx = None; return {"ok": True}

# ---------- retrieval ----------
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
def index():
    global _idx
    if _idx is None:
        with db() as c:
            rows = [dict(r) for r in c.execute("SELECT k.id,k.page,k.text,d.name doc,d.model FROM chunks k JOIN documents d ON d.id=k.doc_id WHERE d.status='ready'")]
        _idx = (rows, BM25Okapi([tok(r["text"]) for r in rows]) if rows else None)
    return _idx

def retrieve(q, models, k=6):
    rows, bm = index()
    if not bm: return []
    sc = bm.get_scores(tok(q)); out, seen = [], set()
    groups = [[i for i, r in enumerate(rows) if r["model"].lower() == m.lower()] for m in models] or [list(range(len(rows)))]
    for g in groups:
        for i in sorted(g or range(len(rows)), key=lambda i: -sc[i])[:k]:
            if i not in seen and sc[i] > 0: seen.add(i); out.append(rows[i])
    return out

SYSTEM = """You are a Hyundai automotive consultant. Answer ONLY from the numbered brochure excerpts provided.
Rules:
- Never invent or recall specifications from memory. If excerpts do not contain a requested fact, say: "The uploaded brochures do not specify <thing>."
- Cite every factual claim with its source tag like [S2].
- For comparisons use a Markdown table (one column per vehicle/variant) covering engine, performance, safety, comfort, technology where supported; write "Not specified in brochures" for gaps.
- For recommendations, ask which needs matter (budget, family size, usage) if unclear, otherwise recommend with reasons tied to cited facts and note trade-offs. Do not state prices unless in the excerpts.
- Use variant names exactly as written in the brochures. Be concise and well structured (headings, bullets)."""

class Chat(BaseModel): message: str; history: list[dict] = []
@app.post("/api/chat")
def chat(b: Chat, u=Depends(user)):
    q = b.message.strip()
    if not q: raise HTTPException(400, "Empty message")
    prior = " ".join(h.get("content", "") for h in b.history[-4:] if h.get("role") == "user")
    models = [m for m in MODELS if re.search(r"\b" + re.escape(m) + r"\b", q, re.I)] or \
             [m for m in MODELS if re.search(r"\b" + re.escape(m) + r"\b", prior, re.I)]
    hits = retrieve(q + " " + " ".join(models), models, 6 if len(models) < 3 else 4)
    if not hits: return {"answer": "The uploaded brochures do not contain information for this question (or no brochures are processed yet).", "sources": []}
    srcs = [{"id": f"S{i+1}", "doc": h["doc"], "model": h["model"], "page": h["page"], "snippet": h["text"][:300]} for i, h in enumerate(hits)]
    ctx = "\n\n".join(f"[S{i+1}] {h['doc']} ({h['model']}), p.{h['page']}:\n{h['text']}" for i, h in enumerate(hits))
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return {"answer": "**GEMINI_API_KEY not set** — showing raw retrieved excerpts only.\n\n" + "\n\n".join(f"- [{s['id']}] {s['snippet']}…" for s in srcs), "sources": srcs}
    hist = [h for h in b.history[-6:] if h.get("role") in ("user", "assistant")]
    while hist and hist[0]["role"] != "user": hist.pop(0)
    contents = [{"role": "user" if h["role"] == "user" else "model", "parts": [{"text": h["content"]}]} for h in hist]
    contents.append({"role": "user", "parts": [{"text": f"Brochure excerpts:\n{ctx}\n\nQuestion: {q}"}]})
    body = json.dumps({"system_instruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                       "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2000}}).encode()
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}:generateContent",
                                 body, {"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=90) as r: data = json.load(r)
        ans = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except urllib.error.HTTPError as e:
        raise HTTPException(502, f"Gemini error {e.code}: {e.read().decode()[:200]}")
    except Exception as e: raise HTTPException(502, f"LLM error: {e}")
    return {"answer": ans, "sources": [s for s in srcs if f"[{s['id']}]" in ans] or srcs}

app.mount("/", StaticFiles(directory="static", html=True))
