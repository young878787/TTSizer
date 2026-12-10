"""H1 試聽抽查：本機網頁依類別／場次隨機抽句播放，標記 ✓／✗ 與備註。

用法（repo 根目錄，不需 GPU）：
  uv run python scripts/listen_ui.py [--config configs/config.yaml] [--port 8765]
      → 瀏覽器開 http://127.0.0.1:8765/（只綁本機）
資料來源：output/metadata/master_metadata.jsonl（啟動時讀入；S6 重跑後重開即可）。
標記追加到 output/reports/listening/review.jsonl，同一片段以最後一筆為準；verdict 為 null 表示清除；
分類規則改版後類別已變的舊標記不列入統計（視為未標記）。「全部重置」把 review.jsonl 封存成 review_<時間>.jsonl。
只用標準函式庫。
"""
import argparse
import json
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ttsizer.core.export_classify import CATEGORIES  # noqa: E402
from ttsizer.utils.cache import read_jsonl  # noqa: E402
from ttsizer.utils.paths import Paths  # noqa: E402

VERDICTS = ("ok", "bad", None)


def load_paths(config: str) -> Paths:
    cfg_path = (ROOT / config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return Paths.from_config(cfg, cfg_path.parent.parent)


def category_of(rec: Dict[str, Any]) -> str:
    c = rec["classification"]
    return f"{c['category']}/{c['tier']}" if c.get("tier") else c["category"]


def parse_range(header: Optional[str], size: int):
    """HTTP Range（單一區段）→（start, end）含頭尾；沒有 Range 回 None；格式不合或超出範圍回 False。"""
    if not header:
        return None
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not m or not (m.group(1) or m.group(2)):
        return False
    if m.group(1):
        start = int(m.group(1))
        end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
    else:
        start, end = max(0, size - int(m.group(2))), size - 1
    return (start, end) if start <= end < size else False


def load_reviews(path: Path) -> Dict[str, Dict[str, Any]]:
    """同一 clip_id 以最後一筆為準；最後一筆 verdict 為 null 視為未標記。"""
    latest: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for r in read_jsonl(path):
            latest[r["clip_id"]] = r
    return {k: v for k, v in latest.items() if v.get("verdict") is not None}


def sample(records: List[Dict[str, Any]], reviews: Dict[str, Dict[str, Any]], category: str = "", vod: str = "",
           n: int = 20, seed: int = 0, unreviewed_only: bool = False) -> List[Dict[str, Any]]:
    pool = [r for r in records if (not category or category_of(r) == category) and (not vod or r["vod_id"] == vod)
            and not (unreviewed_only and r["clip_id"] in reviews)]
    picked = random.Random(seed).sample(pool, min(n, len(pool)))
    return sorted(picked, key=lambda r: r["clip_id"])


def summarize(records: List[Dict[str, Any]], reviews: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """依目前分類統計；標記時的類別與目前不同（規則改過）也照目前類別算。"""
    out = {c: {"total": 0, "ok": 0, "bad": 0} for c in CATEGORIES}
    for r in records:
        s = out.setdefault(category_of(r), {"total": 0, "ok": 0, "bad": 0})
        s["total"] += 1
        v = reviews.get(r["clip_id"], {}).get("verdict")
        if v:
            s[v] += 1
    return out


def row(rec: Dict[str, Any], review: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    ev, ac, asr = rec["audio_events"], rec["acoustic"], rec.get("asr") or {}
    return {
        "clip_id": rec["clip_id"], "vod_id": rec["vod_id"], "category": category_of(rec),
        "reason": rec["classification"]["reason"], "duration": rec["duration"], "spk": rec["speaker"]["cos_sim"],
        "speech": ev["speech"], "singing": ev["singing"], "music": ev["music"], "screaming": ev["screaming"],
        "shout": ev["shout"], "laughter": ev["laughter"], "clipping": ac["clipping_ratio"], "rms_db": ac["rms_db"],
        "cps": asr.get("cps"), "text": asr.get("text", ""),
        "verdict": (review or {}).get("verdict"), "note": (review or {}).get("note", ""),
    }


class State:
    def __init__(self, paths: Paths):
        self.paths = paths
        self.records = read_jsonl(paths.metadata_dir / "master_metadata.jsonl")
        self.by_id = {r["clip_id"]: r for r in self.records}
        self.review_path = paths.reports_dir / "listening" / "review.jsonl"
        # 規則改版後類別變了的舊標記不算（標記是針對當時的類別），檔案內仍保留
        self.reviews = {k: v for k, v in load_reviews(self.review_path).items()
                        if k in self.by_id and v.get("category") == category_of(self.by_id[k])}
        self.lock = threading.Lock()

    def add_review(self, clip_id: str, verdict: Optional[str], note: str) -> Dict[str, Any]:
        rec = self.by_id[clip_id]
        entry = {"clip_id": clip_id, "verdict": verdict, "note": note, "category": category_of(rec),
                 "reason": rec["classification"]["reason"], "rules_version": rec["classification"]["rules_version"],
                 "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self.lock:
            self.review_path.parent.mkdir(parents=True, exist_ok=True)
            with self.review_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if verdict is None:
                self.reviews.pop(clip_id, None)
            else:
                self.reviews[clip_id] = entry
        return entry

    def reset(self) -> Optional[str]:
        """全部重置：review.jsonl 改名封存成 review_<時間>.jsonl（不刪除），回傳封存檔名；沒有標記回 None。"""
        with self.lock:
            self.reviews.clear()
            if not self.review_path.exists():
                return None
            archived = self.review_path.with_name(f"review_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
            n = 1
            while archived.exists():
                archived = self.review_path.with_name(f"review_{time.strftime('%Y%m%d_%H%M%S')}_{n}.jsonl")
                n += 1
            self.review_path.rename(archived)
            return archived.name


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive：減少新連線（本機實測新連線約 3% 會被重置）

        def log_message(self, *args):  # 不洗版
            pass

        def send(self, code: int, body: bytes, ctype: str, headers: Optional[Dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # 瀏覽器切換音檔時會中斷舊請求

        def send_json(self, obj: Any, code: int = 200) -> None:
            self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                return self.send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            if url.path == "/api/meta":
                vods = sorted({r["vod_id"] for r in state.records})
                return self.send_json({"categories": CATEGORIES, "vods": vods,
                                       "stats": summarize(state.records, state.reviews)})
            if url.path == "/api/clips":
                try:
                    n, seed = int(q.get("n", 20)), int(q.get("seed", 0))
                except ValueError:
                    return self.send_json({"error": "n／seed 必須是整數"}, 400)
                picked = sample(state.records, state.reviews, q.get("category", ""), q.get("vod", ""), n, seed,
                                q.get("unreviewed") == "1")
                return self.send_json([row(r, state.reviews.get(r["clip_id"])) for r in picked])
            if url.path.startswith("/audio/"):
                rec = state.by_id.get(unquote(url.path[len("/audio/"):]))
                if rec is None:
                    return self.send_json({"error": "找不到片段"}, 404)
                audio = state.paths.root / rec["audio_path"]
                if not audio.exists():
                    return self.send_json({"error": f"切片不存在：{rec['audio_path']}"}, 404)
                return self.send_audio(audio.read_bytes())
            return self.send_json({"error": "not found"}, 404)

        def send_audio(self, data: bytes) -> None:
            """支援 Range：瀏覽器的 <audio> 會送 Range 請求，只回 200 整檔時部分片段會無法播放或拖動。"""
            rng = parse_range(self.headers.get("Range"), len(data))
            if rng is False:
                return self.send(416, b"", "audio/wav", {"Content-Range": f"bytes */{len(data)}"})
            if rng is None:
                return self.send(200, data, "audio/wav", {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"})
            start, end = rng
            return self.send(206, data[start:end + 1], "audio/wav",
                             {"Accept-Ranges": "bytes", "Cache-Control": "no-cache",
                              "Content-Range": f"bytes {start}-{end}/{len(data)}"})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))  # keep-alive：先讀完本文
            path = urlparse(self.path).path
            if path == "/api/reset":
                return self.send_json({"archived": state.reset()})
            if path != "/api/review":
                return self.send_json({"error": "not found"}, 404)
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self.send_json({"error": "JSON 格式錯誤"}, 400)
            clip_id, verdict, note = body.get("clip_id"), body.get("verdict"), str(body.get("note") or "")
            if clip_id not in state.by_id or verdict not in VERDICTS:
                return self.send_json({"error": "clip_id 或 verdict 不合法（ok／bad／null）"}, 400)
            return self.send_json(state.add_review(clip_id, verdict, note))

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True  # keep-alive 連線不擋關閉
    request_queue_size = 64  # 預設 5：瀏覽器同時開多條連線時 Windows 會直接重置


def make_server(paths: Paths, port: int) -> ThreadingHTTPServer:
    return Server(("127.0.0.1", port), make_handler(State(paths)))


PAGE = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TTSizer 試聽抽查</title>
<style>
:root{--bg:#fafafa;--fg:#222;--card:#fff;--line:#ddd;--muted:#777;--ok:#2e7d32;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1b;--fg:#e6e6e6;--card:#262626;--line:#3a3a3a;--muted:#999}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,"Noto Sans TC",sans-serif}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}
select,input,button{font:inherit;padding:4px 8px}
table{border-collapse:collapse;margin-bottom:12px}td,th{border:1px solid var(--line);padding:2px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin-bottom:8px}
.card.cur{outline:2px solid #1976d2}.card.ok{border-left:6px solid var(--ok)}.card.bad{border-left:6px solid var(--bad)}
.head{display:flex;gap:12px;flex-wrap:wrap;align-items:baseline}.id{font-weight:600}.muted{color:var(--muted);font-size:12px}
.text{font-size:16px;margin:4px 0}audio{width:100%;max-width:520px;height:32px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.note{flex:1;min-width:160px}
.err{color:var(--bad);font-size:12px}
button.ok.on{background:var(--ok);color:#fff}button.bad.on{background:var(--bad);color:#fff}
</style></head><body>
<div class="bar">
  <label>類別 <select id="cat"><option value="">全部</option></select></label>
  <label>場次 <select id="vod"><option value="">全部</option></select></label>
  <label>句數 <input id="n" type="number" value="20" min="1" max="500" style="width:70px"></label>
  <label><input id="unrev" type="checkbox" checked> 只抽未標記</label>
  <label><input id="auto" type="checkbox" checked> 標記後自動播下一句</label>
  <button id="go">重新抽樣</button>
  <button id="reset">全部重置</button>
  <span class="muted">快捷鍵：Space 播放／暫停、1 ✓、2 ✗、↑↓ 切換</span>
</div>
<table id="stats"></table>
<div id="list"></div>
<script>
const $ = s => document.querySelector(s);
let seed = Date.now() % 100000, items = [], cur = 0;
const f3 = x => x == null ? "-" : Number(x).toFixed(3);
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function api(url, opts){
  // 連線偶爾被重置（TypeError: Failed to fetch），自動重試 3 次
  for (let k = 0; ; k++){
    try { return await fetch(url, opts); }
    catch (e){ if (k >= 2) { alert("連線失敗，請再按一次：" + e); throw e; } await sleep(300); }
  }
}
async function meta(){
  const m = await (await api("/api/meta")).json();
  if ($("#cat").options.length === 1){
    m.categories.forEach(c => $("#cat").add(new Option(c, c)));
    m.vods.forEach(v => $("#vod").add(new Option(v, v)));
  }
  let h = "<tr><th>類別</th><th>總數</th><th>已聽</th><th>✓</th><th>✗</th><th>✗ 比例</th></tr>";
  for (const [c, s] of Object.entries(m.stats)){
    const done = s.ok + s.bad;
    h += `<tr><td>${c}</td><td>${s.total}</td><td>${done}</td><td>${s.ok}</td><td>${s.bad}</td><td>${done ? (100*s.bad/done).toFixed(0)+"%" : "-"}</td></tr>`;
  }
  $("#stats").innerHTML = h;
}
function esc(s){ return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
async function load(){
  seed += 1;
  const p = new URLSearchParams({category: $("#cat").value, vod: $("#vod").value, n: $("#n").value, seed,
                                 unreviewed: $("#unrev").checked ? "1" : "0"});
  items = await (await api("/api/clips?" + p)).json();
  $("#list").innerHTML = items.length ? items.map((r, i) => `
    <div class="card ${r.verdict || ""}" id="c${i}">
      <div class="head"><span class="id">${r.clip_id}</span><span>${r.category}</span>
        <span class="muted">reason ${r.reason}｜${r.duration.toFixed(2)} 秒｜spk ${f3(r.spk)}｜speech ${f3(r.speech)}｜sing ${f3(r.singing)}｜music ${f3(r.music)}｜scream ${f3(r.screaming)}｜shout ${f3(r.shout)}｜laugh ${f3(r.laughter)}｜clip ${f3(r.clipping)}｜rms ${r.rms_db} dB｜cps ${r.cps ?? "-"}</span></div>
      <div class="text">${esc(r.text) || '<span class="muted">（無轉錄）</span>'}</div>
      <div class="row"><audio controls preload="none" src="/audio/${r.clip_id}"></audio>
        <button class="ok ${r.verdict === "ok" ? "on" : ""}" data-v="ok">✓ 正確</button>
        <button class="bad ${r.verdict === "bad" ? "on" : ""}" data-v="bad">✗ 錯誤</button>
        <button data-v="">清除</button>
        <input class="note" placeholder="備註（選填，例如：其實是尖叫／別人的聲音）" value="${esc(r.note)}"></div>
      <div class="err" hidden><span></span> <button data-retry>重新載入</button></div>
    </div>`).join("") : '<p class="muted">沒有符合條件的片段</p>';
  items.forEach((r, i) => {
    const card = $("#c" + i);
    card.querySelectorAll("button[data-v]").forEach(b => b.onclick = () => { b.blur(); mark(i, b.dataset.v || null); });
    card.querySelector(".note").onchange = () => r.verdict && mark(i, r.verdict, false);
    const audio = card.querySelector("audio"), err = card.querySelector(".err");
    audio.onplay = () => { pauseOthers(i); select(i); };
    let tries = 0;
    audio.onerror = () => {
      if (tries++ < 2){ audio.src = `/audio/${r.clip_id}?t=${Date.now()}`; audio.load(); play(i); return; }
      err.hidden = false;
      err.querySelector("span").textContent = `無法播放（錯誤碼 ${audio.error ? audio.error.code : "?"}）`;
    };
    card.querySelector("[data-retry]").onclick = () => {
      tries = 0; err.hidden = true; audio.src = `/audio/${r.clip_id}?t=${Date.now()}`; audio.load(); play(i);
    };
  });
  select(0);
  meta();
}
function pauseOthers(i){ document.querySelectorAll("audio").forEach((a, j) => { if (j !== i) a.pause(); }); }
function select(i){
  if (!items.length) return;
  cur = Math.max(0, Math.min(items.length - 1, i));
  document.querySelectorAll(".card").forEach((c, j) => c.classList.toggle("cur", j === cur));
}
function play(i){
  const p = $("#c" + i).querySelector("audio").play();
  if (p) p.catch(e => { if (e.name !== "AbortError") console.warn(e); });
}
async function mark(i, v, advance = true){
  const card = $("#c" + i), note = card.querySelector(".note").value;
  const res = await api("/api/review", {method: "POST", headers: {"Content-Type": "application/json"},
                          body: JSON.stringify({clip_id: items[i].clip_id, verdict: v, note})});
  if (!res.ok){ alert((await res.json()).error); return; }
  items[i].verdict = v;
  card.classList.remove("ok", "bad"); if (v) card.classList.add(v);
  card.querySelector("button.ok").classList.toggle("on", v === "ok");
  card.querySelector("button.bad").classList.toggle("on", v === "bad");
  meta();
  if (advance && v && i + 1 < items.length){
    select(i + 1); $("#c" + cur).scrollIntoView({block: "center"});
    if ($("#auto").checked) play(cur);
  }
}
document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || !items.length) return;
  // 焦點在播放器上時 Space 交給瀏覽器原生處理，避免一次按鍵切換兩次（看起來像按了沒反應）
  if (e.key === " " && e.target.tagName === "AUDIO") return;
  const a = $("#c" + cur).querySelector("audio");
  if (e.key === " "){ e.preventDefault(); a.paused ? play(cur) : a.pause(); }
  else if (e.key === "1") mark(cur, "ok");
  else if (e.key === "2") mark(cur, "bad");
  else if (e.key === "ArrowDown" || e.key === "ArrowUp"){
    e.preventDefault(); a.pause(); select(cur + (e.key === "ArrowDown" ? 1 : -1));
    $("#c" + cur).scrollIntoView({block: "center"});
  }
});
$("#go").onclick = load;
$("#reset").onclick = async () => {
  if (!confirm("清除全部標記並重新抽樣？\n舊標記會封存成 review_<時間>.jsonl，不會刪除。")) return;
  const res = await (await api("/api/reset", {method: "POST"})).json();
  if (res.archived) alert("已封存：" + res.archived);
  load();
};
meta().then(load);
</script></body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = make_server(load_paths(args.config), args.port)
    print(f"試聽頁面：http://127.0.0.1:{server.server_address[1]}/（Ctrl+C 結束）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
