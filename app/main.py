"""
FastAPI 接口入口
运行：uvicorn app.main:app --reload --port 8000
打开：http://localhost:8000      （自带演示页面）
     http://localhost:8000/docs（Swagger 接口文档）
"""

import json
import os
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from app import rag

app = FastAPI(title="企业知识库问答 RAG Demo")

# 文档目录固定到工程根目录下的 docs，避免从其他目录启动时写错位置
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "docs")
os.makedirs(UPLOAD_DIR, exist_ok=True)


class Turn(BaseModel):
    role: str = "user"      # user / assistant
    content: str = ""


class Question(BaseModel):
    question: str
    history: List[Turn] = []   # 多轮对话上下文，前端传最近几轮即可


def _as_dicts(turns: List[Turn]) -> List[dict]:
    return [{"role": t.role, "content": t.content} for t in (turns or [])]


@app.get("/", response_class=HTMLResponse)
def index():
    """一个能直接点着用的页面：上传文档 + 多轮提问 + 看引用"""
    return INDEX_HTML


@app.get("/health")
def health():
    """健康检查：确认服务活着、用的哪种 embedding、知识库里有多少片段"""
    try:
        count = rag.vector_db._collection.count()
    except Exception:
        count = -1
    return {
        "status": "ok",
        "embedding": rag.EMBEDDING_TAG,
        "model": rag.config.MODEL_NAME,
        "chunks_in_kb": count,
        "sim_threshold": rag._threshold(),
        "max_history_turns": rag.MAX_HISTORY_TURNS,
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """上传 TXT / PDF / Word 文档，入库到知识库"""
    allowed = (".txt", ".pdf", ".docx")
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(allowed):
        raise HTTPException(status_code=400, detail="仅支持 txt / pdf / docx")

    file_path = os.path.join(UPLOAD_DIR, filename)
    data = await file.read()
    try:
        with open(file_path, "wb") as f:
            f.write(data)
    except PermissionError:
        # docs 目录不可写时（比如被安全软件或沙箱限制），退到系统临时目录，功能不受影响
        import tempfile

        file_path = os.path.join(tempfile.mkdtemp(prefix="rag_upload_"), filename)
        with open(file_path, "wb") as f:
            f.write(data)

    try:
        count = rag.add_document(file_path, source_name=filename)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"入库失败：{e}")

    return {"filename": filename, "chunks_added": count, "status": "ok"}


@app.post("/ask")
def ask_question(body: Question):
    """根据知识库提问，返回答案和引用来源（一次性返回）"""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        return rag.ask(body.question, _as_dicts(body.history))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"问答失败：{e}")


@app.post("/ask_stream")
def ask_question_stream(body: Question):
    """根据知识库提问，边生成边返回（SSE）。答案逐字出现，引用在最后给出"""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    history = _as_dicts(body.history)

    def event_gen():
        try:
            for ev in rag.ask_stream(body.question, history):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            payload = {"type": "error", "message": f"问答失败：{e}"}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>企业知识库问答 Demo</title>
<style>
  *{box-sizing:border-box}
  body{font-family:-apple-system,"Microsoft YaHei",sans-serif;max-width:860px;margin:0 auto;padding:20px 16px 40px;color:#222;line-height:1.65}
  h1{font-size:21px;margin:0 0 4px}
  .tip{color:#666;font-size:13px;margin-bottom:16px}
  .box{border:1px solid #e5e5e5;border-radius:10px;padding:12px 14px;margin-bottom:14px;background:#fff}
  .box b{font-size:14px}
  input[type=file]{margin:6px 0;font-size:13px}
  button{padding:7px 16px;border:0;border-radius:8px;background:#2b6cf6;color:#fff;font-size:14px;cursor:pointer}
  button:disabled{background:#9db8f5;cursor:default}
  button.ghost{background:#f2f4f7;color:#555}
  #log{font-size:13px;color:#444;margin-top:6px}
  #chat{min-height:120px;margin-bottom:10px}
  .row{display:flex;margin:12px 0}
  .row.user{justify-content:flex-end}
  .bubble{max-width:86%;padding:10px 13px;border-radius:12px;white-space:pre-wrap;word-break:break-word;font-size:14px}
  .user .bubble{background:#2b6cf6;color:#fff;border-bottom-right-radius:4px}
  .bot .bubble{background:#f5f7fa;border:1px solid #e8ebf0;border-bottom-left-radius:4px}
  .bot .bubble.warn{background:#fff7e6;border-color:#ffe0a3;color:#7a5200}
  .src{margin-top:9px;font-size:12.5px;color:#555}
  .src summary{cursor:pointer;color:#2b6cf6;outline:none}
  .src div.item{padding:7px 0;border-top:1px dashed #e2e2e2}
  .tag{display:inline-block;background:#eef3ff;color:#2b6cf6;border-radius:4px;padding:0 6px;margin-right:6px;font-size:11.5px}
  .meta{font-size:11.5px;color:#999;margin-top:8px}
  .cursor{display:inline-block;width:7px;height:15px;background:#2b6cf6;vertical-align:-2px;animation:bl .8s steps(1) infinite}
  @keyframes bl{50%{opacity:0}}
  .inputbar{position:sticky;bottom:0;background:linear-gradient(#fff0,#fff 22%);padding-top:12px}
  textarea{width:100%;height:66px;padding:9px 11px;border:1px solid #ddd;border-radius:9px;font-size:14px;font-family:inherit;resize:vertical}
  .actions{display:flex;gap:8px;align-items:center;margin-top:8px}
  .hint{font-size:12px;color:#999}
</style>
</head>
<body>
<h1>企业知识库问答（RAG）</h1>
<div class="tip">先上传制度、手册等文档，再提问。支持连续追问（说"那第二点呢""周末呢"它能接上），答案带引用来源。</div>

<div class="box">
  <b>文档入库</b>
  <div><input type="file" id="file" accept=".txt,.pdf,.docx"></div>
  <button id="up">上传入库</button>
  <div id="log"></div>
</div>

<div id="chat"></div>

<div class="inputbar">
  <textarea id="q" placeholder="例如：一线城市住宿标准是多少？  然后可以接着问：那其他城市呢？"></textarea>
  <div class="actions">
    <button id="ask">发送</button>
    <button id="clear" class="ghost">清空对话</button>
    <span class="hint" id="hint">Ctrl+Enter 发送</span>
  </div>
</div>

<script>
const log = document.getElementById('log');
const chat = document.getElementById('chat');
const qEl = document.getElementById('q');
const askBtn = document.getElementById('ask');
const esc = s => (s || '').replace(/</g, '&lt;');
let history = [];   // [{role:'user'|'assistant', content:'...'}]

document.getElementById('up').onclick = async () => {
  const f = document.getElementById('file').files[0];
  if (!f) { log.textContent = '请先选择文件'; return; }
  const fd = new FormData(); fd.append('file', f);
  log.textContent = '上传中...';
  const r = await fetch('/upload', {method:'POST', body:fd});
  const j = await r.json();
  log.textContent = r.ok ? `已入库：${j.filename}，切分 ${j.chunks_added} 段` : `失败：${j.detail}`;
};

document.getElementById('clear').onclick = () => {
  history = []; chat.innerHTML = '';
  document.getElementById('hint').textContent = '对话已清空,可以重新开始';
};

function addRow(who, text) {
  const row = document.createElement('div');
  row.className = 'row ' + (who === 'user' ? 'user' : 'bot');
  const b = document.createElement('div');
  b.className = 'bubble';
  b.textContent = text;
  row.appendChild(b);
  chat.appendChild(row);
  window.scrollTo({top: document.body.scrollHeight, behavior:'smooth'});
  return b;
}

async function send() {
  const q = qEl.value.trim();
  if (!q || askBtn.disabled) return;
  qEl.value = '';
  addRow('user', q);
  history.push({role:'user', content:q});

  askBtn.disabled = true;
  const bubble = addRow('bot', '');
  bubble.innerHTML = '<span class="cursor"></span>';
  const wrap = bubble.parentElement;

  const t0 = performance.now();
  let firstAt = null, text = '', doneInfo = null;

  try {
    const r = await fetch('/ask_stream', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question:q, history: history.slice(0, -1).slice(-6)})
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({detail:r.statusText}));
      bubble.textContent = '出错：' + j.detail;
      bubble.classList.add('warn');
      askBtn.disabled = false; return;
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      let i;
      while ((i = buf.indexOf('\\n\\n')) >= 0) {
        const raw = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!raw.startsWith('data:')) continue;
        let ev; try { ev = JSON.parse(raw.slice(5).trim()); } catch(e) { continue; }
        if (ev.type === 'delta') {
          if (firstAt === null) firstAt = performance.now() - t0;
          text += ev.text;
          bubble.innerHTML = esc(text) + '<span class="cursor"></span>';
          window.scrollTo({top: document.body.scrollHeight});
        } else if (ev.type === 'done') {
          doneInfo = ev;
        } else if (ev.type === 'error') {
          text += '\\n[出错] ' + ev.message;
          bubble.textContent = text;
        }
      }
    }
  } catch (e) {
    bubble.textContent = '网络出错：' + e.message;
    bubble.classList.add('warn');
    askBtn.disabled = false; return;
  }

  bubble.textContent = text;
  if (doneInfo && doneInfo.grounded === false) bubble.classList.add('warn');
  if (doneInfo) {
    history.push({role:'assistant', content: doneInfo.answer || text});

    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = `首字 ${(firstAt||0).toFixed(2)}s · 整段 ${((performance.now()-t0)/1000).toFixed(2)}s · 相关度 ${doneInfo.top_score}（阈值 ${doneInfo.threshold}） · 缓存命中：${doneInfo.cache_hit ? '是' : '否'}`;
    wrap.appendChild(meta);

    if (doneInfo.sources && doneInfo.sources.length) {
      const det = document.createElement('details');
      det.className = 'src';
      det.innerHTML = '<summary>查看引用（' + doneInfo.sources.length + ' 段原文）</summary>' +
        doneInfo.sources.map(s => `<div class="item"><span class="tag">${esc(s.source)}</span><span class="tag">相关度 ${s.score}</span>${esc(s.content)}</div>`).join('');
      wrap.appendChild(det);
    }
  }
  askBtn.disabled = false;
  document.getElementById('hint').textContent = '已经是第 ' + (history.length / 2 | 0) + ' 轮，可以继续追问';
}

askBtn.onclick = send;
qEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
});
</script>
</body>
</html>"""
