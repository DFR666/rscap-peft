"""Build the blind human-evaluation package for E6 (UCM test, 50 images).

Outputs (outputs/human_eval/):
  items.csv        one row per (image, candidate): refs + caption + empty score columns
  answer_key.csv   item_id, slot -> system (kept separate from the scorer)
  human_eval.html  single-file scoring page (image + 5 refs + 6 shuffled captions,
                   3 dimensions scored 1-5, progress saved in localStorage, CSV export)
  README.txt       scoring instructions (Chinese)

Systems: zero-shot, linear, LoRA A+B, LoRA ABCD (best), full FT, plus one
mismatch negative (caption of a different image from full FT) as a sanity check.
"""
import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "human_eval")
DATA = os.path.join(ROOT, "data", "processed", "ucm")
N_IMAGES = 50
SEED = 2026

SYSTEMS = [
    ("zero-shot", os.path.join(ROOT, "outputs", "eval_ucm_test_base.json")),
    ("linear", os.path.join(ROOT, "outputs", "eval_ucm_linear_s42_test.json")),
    ("lora_AB", os.path.join(ROOT, "outputs", "eval_ucm_lora_AB_s42_test.json")),
    ("lora_ABCD", os.path.join(ROOT, "outputs", "eval_ucm_lora_ABCD_lr1e-3_test.json")),
    ("full", os.path.join(ROOT, "outputs", "eval_ucm_full_s42_test.json")),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = json.load(open(os.path.join(DATA, "test.json"), encoding="utf-8"))
    rng = random.Random(SEED)
    sampled = rng.sample(recs, N_IMAGES)
    preds = {name: json.load(open(p, encoding="utf-8"))["predictions"] for name, p in SYSTEMS}
    all_ids = [r["image_id"] for r in recs]

    items = []
    key_rows = []
    csv_rows = []
    for k, r in enumerate(sampled):
        iid = r["image_id"]
        other = iid
        while other == iid:
            other = rng.choice(all_ids)
        cands = [(name, preds[name][iid]) for name, _ in SYSTEMS]
        cands.append(("neg_mismatch", preds["full"][other]))
        rng.shuffle(cands)
        item = {
            "item_id": "ucm_%02d" % (k + 1),
            "image_id": iid,
            "image": "data/processed/ucm/images/" + r["filename"],
            "refs": r["captions"],
            "cands": [],
        }
        for slot, (sysname, cap) in enumerate(cands):
            item["cands"].append({"slot": slot, "caption": cap})
            key_rows.append({"item_id": item["item_id"], "slot": slot, "system": sysname,
                             "image_id": iid, "source_image_id": other if sysname == "neg_mismatch" else iid})
            csv_rows.append({"item_id": item["item_id"], "slot": slot, "image_file": r["filename"],
                             "caption": cap, "relevance": "", "accuracy": "", "fluency": "", "notes": ""})
        items.append(item)

    with open(os.path.join(OUT, "answer_key.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "slot", "system", "image_id", "source_image_id"])
        w.writeheader()
        w.writerows(key_rows)

    with open(os.path.join(OUT, "items.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "slot", "image_file", "caption", "relevance", "accuracy", "fluency", "notes"])
        w.writeheader()
        w.writerows(csv_rows)

    html = TEMPLATE.replace("__DATA__", json.dumps(items, ensure_ascii=False))
    with open(os.path.join(OUT, "human_eval.html"), "w", encoding="utf-8") as f:
        f.write(html)

    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "盲评说明（UCM 测试集 50 张图，每图 6 条候选描述，顺序已随机打乱）\n"
            "1. 打开 human_eval.html（浏览器），逐图查看图像与 5 条参考描述。\n"
            "2. 对每条候选描述按 3 个维度打 1-5 分：\n"
            "   - 相关性（Relevance）：是否描述了图中的主要地物/场景，是否切题。\n"
            "   - 准确性（Accuracy）：地物类别、数量、颜色、空间关系是否与图像一致（与参考无关，只看图）。\n"
            "   - 流畅性（Fluency）：语法是否正确、是否自然、有无重复/堆砌/残缺。\n"
            "   1=完全不符/不可读，2=明显错误，3=部分正确/基本可读，4=较好，5=完全正确且自然。\n"
            "3. 评分进度自动保存在浏览器本地；完成后点「导出 CSV」保存 human_eval_scores.csv。\n"
            "4. 不要猜测候选来自哪个系统；同分可给相同分数。\n"
            "5. 如对某条有特别说明（如 hallucination、模板化），写在备注栏。\n"
        )
    print("items:", len(items), "candidates:", len(key_rows))
    print("written to", OUT)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>图像描述盲评</title>
<style>
  :root { --bg:#f5f4f0; --card:#fff; --ink:#1f2328; --muted:#6b7280; --line:#e5e7eb; --accent:#2f6feb; --ok:#1a7f37; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font-family: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
  header { position: sticky; top:0; background:#fff; border-bottom:1px solid var(--line); padding:10px 18px; display:flex; gap:14px; align-items:center; z-index:10; }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  .grow { flex:1; }
  button { border:1px solid var(--line); background:#fff; color:var(--ink); padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .wrap { max-width: 1180px; margin: 18px auto; padding: 0 16px; display:grid; grid-template-columns: 380px 1fr; gap:18px; }
  .left { position: sticky; top:64px; align-self:start; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }
  .left img { width:100%; border-radius:8px; display:block; background:#eee; }
  .refs { margin-top:10px; font-size:13px; color:var(--muted); line-height:1.55; }
  .refs b { color:var(--ink); }
  .cands { display:flex; flex-direction:column; gap:10px; }
  .cand { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .cand .cap { font-size:15px; line-height:1.45; margin-bottom:8px; }
  .cand .slot { color:var(--muted); font-size:12px; margin-right:6px; }
  .row { display:flex; align-items:center; gap:8px; margin:4px 0; font-size:13px; flex-wrap:wrap; }
  .row .lab { width:64px; color:var(--muted); }
  .sc { display:inline-flex; border:1px solid var(--line); border-radius:6px; overflow:hidden; }
  .sc button { border:none; border-radius:0; border-right:1px solid var(--line); width:34px; padding:4px 0; font-size:13px; }
  .sc button:last-child { border-right:none; }
  .sc button.on { background:var(--accent); color:#fff; }
  .note { width:100%; border:1px solid var(--line); border-radius:6px; padding:4px 8px; font-size:12px; margin-top:4px; }
  .foot { display:flex; gap:10px; justify-content:flex-end; margin:14px 0 40px; }
  .bar { height:4px; background:var(--line); border-radius:2px; overflow:hidden; flex:0 0 140px; }
  .bar i { display:block; height:100%; background:var(--ok); width:0; }
  .hint { font-size:12px; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>图像描述盲评</h1>
  <span class="hint" id="pos"></span>
  <div class="bar"><i id="bar"></i></div>
  <div class="grow"></div>
  <button id="prev">上一图</button>
  <button id="next" class="primary">下一图</button>
  <button id="export">导出 CSV</button>
</header>
<div class="wrap">
  <div class="left">
    <img id="img" alt="image">
    <div class="refs" id="refs"></div>
    <div class="hint" style="margin-top:10px">1=完全不符/不可读 · 3=部分正确 · 5=完全正确且自然</div>
  </div>
  <div>
    <div class="cands" id="cands"></div>
    <div class="foot">
      <button id="prev2">上一图</button>
      <button id="next2" class="primary">下一图</button>
    </div>
  </div>
</div>
<script>
const DATA = __DATA__;
const DIMS = [["relevance","相关性"],["accuracy","准确性"],["fluency","流畅性"]];
const KEY = "rs_cap_human_eval_v1";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch(e) { state = {}; }
let cur = 0;

function save() { localStorage.setItem(KEY, JSON.stringify(state)); }
function itemState(id) { if (!state[id]) state[id] = {}; return state[id]; }
function doneCount() {
  let n = 0;
  for (const it of DATA) {
    const st = itemState(it.item_id);
    const all = it.cands.every(c => DIMS.every(([d]) => st[c.slot] && st[c.slot][d]));
    if (all) n++;
  }
  return n;
}
function render() {
  const it = DATA[cur];
  document.getElementById("pos").textContent = `第 ${cur+1} / ${DATA.length} 张 · 已完成 ${doneCount()} 张`;
  document.getElementById("bar").style.width = (doneCount()/DATA.length*100) + "%";
  document.getElementById("img").src = "../../" + it.image;
  document.getElementById("refs").innerHTML = "<b>参考描述：</b><br>" + it.refs.map((r,i)=>`${i+1}. ${r}`).join("<br>");
  const st = itemState(it.item_id);
  const box = document.getElementById("cands");
  box.innerHTML = "";
  it.cands.forEach(c => {
    const div = document.createElement("div");
    div.className = "cand";
    let html = `<div class="cap"><span class="slot">#${c.slot+1}</span>${escapeHtml(c.caption)}</div>`;
    DIMS.forEach(([d, lab]) => {
      const val = st[c.slot] ? st[c.slot][d] : null;
      html += `<div class="row"><span class="lab">${lab}</span><span class="sc" data-slot="${c.slot}" data-dim="${d}">`;
      for (let v=1; v<=5; v++) html += `<button data-v="${v}" class="${val===v?"on":""}">${v}</button>`;
      html += `</span></div>`;
    });
    html += `<input class="note" data-slot="${c.slot}" placeholder="备注（可选）" value="${escapeAttr((st[c.slot]&&st[c.slot].note)||"")}">`;
    div.innerHTML = html;
    box.appendChild(div);
  });
  document.getElementById("prev").disabled = cur === 0;
  document.getElementById("prev2").disabled = cur === 0;
  document.getElementById("next").disabled = cur === DATA.length - 1;
  document.getElementById("next2").disabled = cur === DATA.length - 1;
}
function escapeHtml(s) { return s.replace(/[&<>"]/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[m])); }
function escapeAttr(s) { return escapeHtml(String(s)); }
document.getElementById("cands").addEventListener("click", e => {
  const btn = e.target.closest("button[data-v]");
  if (!btn) return;
  const sc = btn.parentElement;
  const slot = +sc.dataset.slot, dim = sc.dataset.dim, v = +btn.dataset.v;
  const it = DATA[cur]; const st = itemState(it.item_id);
  if (!st[slot]) st[slot] = {};
  st[slot][dim] = v;
  save(); render();
});
document.getElementById("cands").addEventListener("input", e => {
  if (!e.target.classList.contains("note")) return;
  const slot = +e.target.dataset.slot;
  const it = DATA[cur]; const st = itemState(it.item_id);
  if (!st[slot]) st[slot] = {};
  st[slot].note = e.target.value;
  save();
});
function go(d) { cur = Math.max(0, Math.min(DATA.length-1, cur + d)); render(); window.scrollTo(0,0); }
document.getElementById("prev").onclick = () => go(-1);
document.getElementById("prev2").onclick = () => go(-1);
document.getElementById("next").onclick = () => go(1);
document.getElementById("next2").onclick = () => go(1);
document.getElementById("export").onclick = () => {
  const rows = [["item_id","slot","relevance","accuracy","fluency","notes"]];
  for (const it of DATA) {
    const st = itemState(it.item_id);
    for (const c of it.cands) {
      const s = st[c.slot] || {};
      rows.push([it.item_id, c.slot, s.relevance||"", s.accuracy||"", s.fluency||"", (s.note||"").replace(/[\r\n,]/g," ")]);
    }
  }
  const csv = "\ufeff" + rows.map(r => r.join(",")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type:"text/csv"}));
  a.download = "human_eval_scores.csv";
  a.click();
};
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
