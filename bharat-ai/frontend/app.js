/* Bharat AI web UI (Part 6A). Plain JavaScript, no libraries, no network calls except to the local backend. */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const API = ""; // same origin: the backend serves this page
const LANGS = [["auto","Same as me"],["en","English"],["ta","Tamil"],["hi","Hindi"],["te","Telugu"],["kn","Kannada"],["ml","Malayalam"],
  ["bn","Bengali"],["mr","Marathi"],["gu","Gujarati"],["pa","Punjabi"],["or","Odia"],["as","Assamese"]];
const state = { docs: [], convs: [], cid: null, busy: false, abort: null, polling: null, sources: {} };

const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function api(path, opts = {}) {
  const r = await fetch(API + path, { headers: opts.body && !(opts.body instanceof Blob) ? {"Content-Type":"application/json"} : {}, ...opts,
    body: opts.body && !(opts.body instanceof Blob) ? JSON.stringify(opts.body) : opts.body });
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = j.detail || j.message || m; } catch {} throw new Error(typeof m === "string" ? m : JSON.stringify(m)); }
  return r.json();
}

/* ---------- rendering of one answer: escape first, then add citations and light formatting ---------- */
function renderText(text, sources) {
  let h = esc(text).replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br>");
  h = h.replace(/\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]/g, (m, g) => g.split(/[,;]/).map(x => {
    const n = parseInt(x, 10), ok = sources && sources[n - 1];
    return `<span class="cite${ok ? "" : " bad"}" data-n="${n}">${n}</span>`; }).join(""));
  return h;
}

/* ---------- views ---------- */
function showView(v) {
  document.querySelectorAll(".view").forEach(e => e.classList.toggle("active", e.id === "view-" + v));
  document.querySelectorAll(".tab").forEach(e => e.classList.toggle("active", e.dataset.view === v));
  if (v === "kb") loadKb(); if (v === "settings") loadSettings();
}
document.querySelectorAll(".tab").forEach(b => b.onclick = () => showView(b.dataset.view));

/* ---------- conversations ---------- */
async function loadConvs() {
  state.convs = await api("/conversations");
  $("#convList").innerHTML = state.convs.map(c => `<div class="conv${c.id === state.cid ? " active" : ""}" data-id="${c.id}" title="${esc(c.title)}">${esc(c.title)}</div>`).join("") || '<div class="muted small">No chats yet.</div>';
  document.querySelectorAll(".conv").forEach(e => e.onclick = () => openConv(e.dataset.id));
}
async function newConv() {
  const c = await api("/conversations", { method: "POST", body: { title: "New chat", kb_enabled: true } });
  await loadConvs(); await openConv(c.id); showView("chat"); $("#input").focus();
}
async function openConv(id) {
  const c = await api("/conversations/" + id);
  state.cid = id; state.sources = {};
  $("#convTitle").value = c.title === "New chat" ? "" : c.title;
  $("#selLang").value = c.response_language || "auto";
  $("#selScript").value = c.script_preference || "auto";
  $("#messages").innerHTML = "";
  for (const m of c.messages) {
    if (m.role === "system") continue;
    const meta = m.meta || {};
    const el = addMsg(m.role, m.content, meta.sources || null);
    if (m.role === "assistant" && meta.route) addMeta(el, meta.route, null, meta.retried);
  }
  scrollDown(); loadConvs();
}
function scrollDown() { const m = $("#messages"); m.scrollTop = m.scrollHeight; }
function addMsg(role, text, sources) {
  const el = document.createElement("div");
  el.className = "msg " + role; el.dataset.raw = text; el._sources = sources;
  el.innerHTML = `<div class="body">${renderText(text, sources)}</div>`;
  $("#messages").appendChild(el); if (sources) renderSources(el, sources); return el;
}
function addMeta(el, route, stats, retried) {
  let m = el.querySelector(".meta"); if (!m) { m = document.createElement("div"); m.className = "meta"; el.appendChild(m); }
  const bits = [];
  if (route) bits.push(`<span class="chip">replying in ${esc(route.target_label)} (${esc(route.target_script)})</span>`);
  if (retried) bits.push('<span class="chip">language corrected once</span>');
  if (stats && stats.gen_tok_s) bits.push(`<span class="chip">${stats.gen_tok_s} tok/s</span>`);
  if (stats && stats.ttft_s != null) bits.push(`<span class="chip">first token ${stats.ttft_s}s</span>`);
  m.innerHTML = bits.join("");
  if (el.classList.contains("assistant") && (el.dataset.raw || "").length > 1) {
    const b = document.createElement("button"); b.className = "ghost small"; b.textContent = "Listen"; b.title = "Read aloud with a Windows voice";
    b.onclick = async () => { try { b.disabled = true;
      const r = await fetch("/extras/speak", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({ text: (el.dataset.raw || "").replace(/\[\d+(?:\s*[,;]\s*\d+)*\]/g, ""), language: (route && route.target_language) || "en" }) });
      if (!r.ok) { const j = await r.json().catch(() => ({})); alert(j.detail || r.statusText); } else { new Audio(URL.createObjectURL(await r.blob())).play(); }
    } catch (e) { alert(e.message); } finally { b.disabled = false; } };
    m.appendChild(b);
  }
}
function addNote(el, text, err) { const n = document.createElement("div"); n.className = "note" + (err ? " err" : ""); n.textContent = text; el.appendChild(n); }
function renderSources(el, sources) {
  let box = el.querySelector(".sources"); if (box) box.remove();
  if (!sources || !sources.length) return;
  box = document.createElement("div"); box.className = "sources";
  box.innerHTML = "<div class='muted small'>Sources</div>" + sources.map(s =>
    `<div class="src" data-n="${s.n}"><b>[${s.n}]</b> ${esc(s.doc)}, ${s.page_start === s.page_end ? "page " + s.page_start : "pages " + s.page_start + "-" + s.page_end}<div class="muted small">${esc(s.snippet)}</div></div>`).join("");
  el.appendChild(box);
}
$("#messages").addEventListener("click", e => {
  const t = e.target.closest(".cite, .src"); if (!t) return;
  const msg = t.closest(".msg"), s = (msg._sources || [])[parseInt(t.dataset.n, 10) - 1];
  if (s) showSource(s);
});
async function showSource(s) {
  const body = $("#modalBody"); $("#modal").hidden = false;
  body.innerHTML = `<h3>${esc(s.doc)} - ${s.page_start === s.page_end ? "page " + s.page_start : "pages " + s.page_start + "-" + s.page_end}</h3><div class="muted small">Passage used for the answer</div><pre>loading...</pre><p><button class="ghost" id="fullPage">Show the whole page</button></p><div id="pageBox"></div>`;
  try { const c = await api("/rag/chunks/" + s.chunk_id); body.querySelector("pre").textContent = c.text; } catch (e) { body.querySelector("pre").textContent = s.snippet; }
  $("#fullPage").onclick = async () => { try { const p = await api(`/rag/documents/${s.doc_id}/pages/${s.page_start}`);
    $("#pageBox").innerHTML = `<div class="muted small">Page ${p.page_no} text as the app read it (${esc(p.method)}${p.legacy_font ? ", old-font page" : ""})</div><pre></pre>`; $("#pageBox pre").textContent = p.text; } catch (e) { $("#pageBox").textContent = e.message; } };
}
$("#modalClose").onclick = () => $("#modal").hidden = true;
$("#modal").onclick = e => { if (e.target.id === "modal") $("#modal").hidden = true; };

/* ---------- sending ---------- */
async function send(regenerate = false) {
  if (state.busy) return;
  const text = $("#input").value.trim();
  if (!regenerate && !text) return;
  if (!state.cid) { const c = await api("/conversations", { method: "POST", body: { kb_enabled: true } }); state.cid = c.id; await loadConvs(); }
  if (!state.docs.length) { showEmpty(); addNote(addMsg("assistant", "Please upload a document first. I only answer from your documents.", null), "Use '+ Add document' above, or the Documents tab.", false); return; }
  if (state.docs.some(d => d.status === "processing") && !state.docs.some(d => d.status === "ready")) { alert("Your document is still being read. Please wait a moment."); return; }
  setBusy(true);
  if (regenerate) { const last = [...document.querySelectorAll(".msg")].pop(); if (last && last.classList.contains("assistant")) last.remove(); }
  else { addMsg("user", text); $("#input").value = ""; }
  const el = addMsg("assistant", "", null); el.querySelector(".body").innerHTML = '<span class="muted">...</span>';
  let acc = "", sources = null, route = null, retried = false, stats = null;
  const lang = $("#selLang").value, script = $("#selScript").value;
  state.abort = new AbortController();
  try {
    const r = await fetch(`/conversations/${state.cid}/chat`, { method: "POST", signal: state.abort.signal, headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ message: text, regenerate, use_kb: true,
        doc_ids: $("#selDoc").value ? [Number($("#selDoc").value)] : null,
        response_language: lang === "auto" ? null : lang, script_preference: script === "auto" ? null : script }) });
    if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { done, value } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!chunk.startsWith("data: ")) continue;
        let ev; try { ev = JSON.parse(chunk.slice(6)); } catch { continue; }
        if (ev.type === "route") { route = ev; addMeta(el, route); }
        else if (ev.type === "sources") { sources = ev.sources; el._sources = sources; renderSources(el, sources); }
        else if (ev.type === "token") { acc += ev.text; el.querySelector(".body").innerHTML = renderText(acc, sources); }
        else if (ev.type === "reset") { acc = ""; el.querySelector(".body").innerHTML = '<span class="muted">checking the answer against your documents...</span>'; }
        else if (ev.type === "retry") { retried = true; }
        else if (ev.type === "warning" || ev.type === "info") addNote(el, ev.message, false);
        else if (ev.type === "citations") { el._cit = ev; if (ev.invalid_removed && ev.invalid_removed.length) addNote(el, "Removed citation(s) that pointed to no source: " + ev.invalid_removed.join(", "), false);
          else if (sources && sources.length && ev.no_citations && !ev.not_found) addNote(el, "The model gave no source numbers for this answer. The sources listed below are search results, not verified citations.", false);
          else if (ev.unsupported && ev.unsupported.length) addNote(el, "Some sentences may not be fully supported by the cited source. Click the source numbers to check.", false);
          else if (ev.number_mismatches && ev.number_mismatches.length) addNote(el, "A number in the answer was not found in the sources: " + ev.number_mismatches.map(x => x.number).join(", "), false); }
        else if (ev.type === "error") { addNote(el, ev.message, true); }
        else if (ev.type === "done") { stats = ev.stats; if (ev.final_text != null) acc = ev.final_text; el.querySelector(".body").innerHTML = renderText(acc, sources); addMeta(el, route, stats, ev.retried || retried); }
        scrollDown();
      }
    }
  } catch (e) { if (e.name !== "AbortError") addNote(el, e.message, true); else addNote(el, "Stopped.", false); }
  el.dataset.raw = acc; if (route) addMeta(el, route, stats, retried); setBusy(false); loadConvs();
}
function setBusy(b) { state.busy = b; $("#send").disabled = b; $("#stop").style.display = b ? "" : "none"; }
$("#send").onclick = () => send(false);
$("#regen").onclick = () => send(true);
$("#stop").onclick = () => state.abort && state.abort.abort();
$("#input").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(false); } });
$("#newChat").onclick = newConv;
$("#delConv").onclick = async () => { if (state.cid && confirm("Delete this chat?")) { await api("/conversations/" + state.cid, { method: "DELETE" }); state.cid = null; $("#messages").innerHTML = ""; await loadConvs(); } };
$("#convTitle").onchange = async () => { if (state.cid) { await api("/conversations/" + state.cid, { method: "PATCH", body: { title: $("#convTitle").value || "New chat" } }); loadConvs(); } };
for (const id of ["selLang", "selScript"]) $("#" + id).onchange = async () => {
  if (!state.cid) return;
  await api("/conversations/" + state.cid, { method: "PATCH", body: { response_language: $("#selLang").value === "auto" ? "" : $("#selLang").value, script_preference: $("#selScript").value, kb_enabled: true } }); };
$("#selLang").innerHTML = LANGS.map(([c, n]) => `<option value="${c}">${n}</option>`).join("");

/* ---------- knowledge base ---------- */
function renderDocSelect(docs) {
  state.docs = docs;
  const sel = $("#selDoc");
  const prev = sel.value;
  const ready = docs.filter(d => d.status === "ready");
  sel.innerHTML = '<option value="">All my documents</option>' + ready.map(d => `<option value="${d.id}">${esc(d.name)}</option>`).join("");
  if (prev && ready.some(d => String(d.id) === prev)) sel.value = prev;
  else if (ready.length === 1) sel.value = String(ready[0].id);
  showEmpty();
}
function showEmpty() {
  const box = $("#emptyState"), has = state.docs.some(d => d.status === "ready"), busy = state.docs.some(d => d.status === "processing");
  box.hidden = has;
  if (!has) box.innerHTML = busy ? "<h3>Reading your document...</h3><p class='muted'>This can take a minute for long or scanned files.</p>"
    : "<h3>Upload a document to start</h3><p class='muted'>Drop a PDF, Word, PowerPoint or text file here (or click <b>+ Add document</b>). Then ask questions in Tamil, Hindi, English or any Indian language. I answer only from your document.</p>";
}
async function refreshDocs() {
  try { const docs = await api("/rag/documents"); renderDocSelect(docs);
    clearTimeout(state.docPoll); if (docs.some(d => d.status === "processing")) state.docPoll = setTimeout(refreshDocs, 1500); } catch (e) {}
}

async function loadKb() {
  try {
    const [st, docs] = await Promise.all([api("/rag/status"), api("/rag/documents")]);
    renderDocSelect(docs);
    $("#kbStatus").textContent = `${st.documents} documents, ${st.chunks} passages. Search: ${st.embedding_model ? "keyword + meaning (" + st.embedding_model + ")" : "keyword only"}. OCR: ${st.ocr.available ? "on (" + st.ocr.languages.join("+") + ")" : "off"}`;
    $("#docList").innerHTML = docs.length ? `<table><tr><th>File</th><th>Status</th><th>Pages</th><th>Passages</th><th>Notes</th><th></th></tr>` + docs.map(d => {
      const m = d.meta || {}, bm = m.pages_by_method || {}, p = d.progress;
      const notes = [bm.ocr ? bm.ocr + " page(s) read with OCR" : "", (m.legacy_pages || []).length ? (m.legacy_pages.length + " old-font page(s)") : "", bm.skipped || bm.empty ? ((bm.skipped || 0) + (bm.empty || 0)) + " page(s) unreadable" : "", m.tables ? m.tables + " table(s)" : "", ...(m.warnings || [])].filter(Boolean);
      return `<tr><td><a href="#" class="link" data-doc="${d.id}">${esc(d.name)}</a></td><td class="status-${d.status}">${esc(d.status)}${p ? " (" + esc(p.stage) + " " + p.done + "/" + p.total + ")" : ""}${d.error ? "<br><span class='small'>" + esc(d.error) + "</span>" : ""}</td><td>${d.n_pages}</td><td>${d.n_chunks}</td><td class="small">${notes.map(esc).join("<br>")}</td><td><button class="ghost" data-del="${d.id}">Delete</button></td></tr>`; }).join("") + "</table>" : '<p class="muted">No documents yet.</p>';
    document.querySelectorAll("[data-del]").forEach(b => b.onclick = async () => { if (confirm("Remove this document from the knowledge base?")) { await api("/rag/documents/" + b.dataset.del, { method: "DELETE" }); loadKb(); } });
    document.querySelectorAll("[data-doc]").forEach(a => a.onclick = ev => { ev.preventDefault(); showDoc(a.dataset.doc); });
    const busy = docs.some(d => d.status === "processing");
    clearTimeout(state.polling); if (busy) state.polling = setTimeout(loadKb, 1500);
  } catch (e) { $("#kbStatus").textContent = e.message; }
}
async function showDoc(id) {
  const d = await api("/rag/documents/" + id);
  $("#docDetail").innerHTML = `<h3>${esc(d.name)}</h3><table><tr><th>Page</th><th>Read by</th><th>Quality</th><th>Language</th><th>Tables</th><th>Note</th></tr>` +
    d.pages.map(p => `<tr><td>${p.page_no}</td><td>${esc(p.method)}${p.legacy_font ? " (old font)" : ""}</td><td>${p.quality}</td><td>${esc(p.lang || "")}</td><td>${p.n_tables || ""}</td><td class="small">${esc(p.note || "")}${p.legacy_reason ? "<br>" + esc(p.legacy_reason) : ""}</td></tr>`).join("") + "</table>";
}
async function upload(files) {
  for (const f of files) {
    try {
      const r = await fetch("/rag/documents?filename=" + encodeURIComponent(f.name), { method: "POST", body: f });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) { alert(f.name + ": " + (j.detail || r.statusText)); continue; }
      if (j.status === "duplicate") { alert(f.name + ": " + (j.message || "This file is already in the knowledge base.")); continue; }
    } catch (e) { alert(f.name + ": " + e.message); }
  }
  loadKb(); refreshDocs();
}
$("#chatFile").onchange = e => { upload([...e.target.files]); e.target.value = ""; };
["dragover", "dragenter"].forEach(t => $("#view-chat").addEventListener(t, e => e.preventDefault()));
$("#view-chat").addEventListener("drop", e => { e.preventDefault(); if (e.dataTransfer.files.length) upload([...e.dataTransfer.files]); });
const drop = $("#drop");
["dragover", "dragenter"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => upload([...e.dataTransfer.files]));
$("#fileInput").onchange = e => upload([...e.target.files]);

/* ---------- settings ---------- */
const FIELDS = [["strict_documents","Document mode (strict=docs only, hybrid=docs+general, off=general)","select:strict,hybrid,off"],["model","Chat model (Ollama name)","text"],["num_ctx","Context window (tokens)","number"],["num_predict","Max reply length (tokens)","number"],
  ["temperature","Temperature","number"],["embed_model","Embedding model (auto, none, hash-ngram, bge-m3 ...)","text"],["rag_top_k","Passages sent to the model","number"],
  ["rag_rewrite","Rewrite questions for search","select:auto,always,never"],["rag_min_dense","'Not found' threshold (0 = automatic)","number"],["fewshot_k","Thanglish examples per prompt","number"],
  ["check_response","Check reply language and retry once","checkbox"],["tesseract_cmd","Tesseract path (blank = automatic)","text"],["ocr_langs","OCR languages","text"],["system_prompt","System prompt","textarea"]];
async function loadSettings() {
  const s = await api("/settings");
  if (s.strict_documents === true) s.strict_documents = "strict";
  if (s.strict_documents === false) s.strict_documents = "off";
  $("#settingsForm").innerHTML = FIELDS.map(([k, label, type]) => {
    let inp; if (type === "textarea") inp = `<textarea name="${k}" rows="5">${esc(s[k])}</textarea>`;
    else if (type === "checkbox") inp = `<input type="checkbox" name="${k}" ${s[k] ? "checked" : ""}>`;
    else if (type.startsWith("select:")) inp = `<select name="${k}">${type.slice(7).split(",").map(o => `<option ${o === s[k] ? "selected" : ""}>${o}</option>`).join("")}</select>`;
    else inp = `<input type="${type}" step="any" name="${k}" value="${esc(s[k])}">`;
    return `<label>${label}</label>${inp}`; }).join("") + '<div class="full"><button class="primary" type="submit">Save</button> <span id="saveMsg" class="muted"></span></div>';
  $("#settingsForm").onsubmit = async e => { e.preventDefault(); const patch = {};
    for (const [k, , type] of FIELDS) { const el = $(`[name=${k}]`); patch[k] = type === "checkbox" ? el.checked : type === "number" ? parseFloat(el.value) : el.value; }
    try { await api("/settings", { method: "PUT", body: patch }); $("#saveMsg").textContent = "Saved."; } catch (er) { $("#saveMsg").textContent = er.message; } };
  try { const h = await api("/health"); $("#healthBox").textContent = JSON.stringify(h, null, 2); } catch (e) { $("#healthBox").textContent = e.message; }
}
async function health() {
  const b = $("#healthBadge");
  try { const h = await api("/health"); b.textContent = h.status === "ok" ? "ready" : "check setup"; b.className = "badge " + (h.status === "ok" ? "ok" : "bad"); b.title = h.hint || ("model " + h.model); }
  catch { b.textContent = "offline"; b.className = "badge bad"; }
}
health(); setInterval(health, 15000); loadConvs().then(refreshDocs);
