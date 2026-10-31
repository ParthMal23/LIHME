"""The monitor page: one self-contained HTML document. All data goes in via textContent."""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LIHME run monitor</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2128;--mut:#6a737d;--line:#e1e4e8;--acc:#2f6feb;--bad:#c62828;--badbg:#fdecea;--ok:#1b7f3b;--newbg:#fff6c2}
@media (prefers-color-scheme:dark){:root{--bg:#0f1318;--card:#171c23;--fg:#e6e9ee;--mut:#8b95a1;--line:#2a313a;--acc:#5b9bff;--bad:#ff8a80;--badbg:#3a1d1d;--ok:#5fd37f;--newbg:#4a4210}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}
header{display:flex;flex-wrap:wrap;gap:8px 24px;align-items:baseline;margin-bottom:12px}
h1{font-size:18px;margin:0}h2{font-size:13px;margin:0 0 8px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}
.num{font-size:26px;font-weight:600}.mut{color:var(--mut)}.ok{color:var(--ok)}.bad{color:var(--bad)}
.bar{height:10px;background:var(--line);border-radius:5px;overflow:hidden;margin:4px 0 8px}
.bar>div{height:100%;background:var(--acc);width:0}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
th{color:var(--mut);font-weight:500}.drop td{background:var(--badbg)}
details{margin-left:14px}summary{cursor:pointer;padding:2px 0}.cnt{color:var(--mut)}
.fact{margin-left:28px;padding:2px 4px;border-radius:4px}.fact.old{text-decoration:line-through;color:var(--mut)}
.fact.new{background:var(--newbg)}.imp{display:inline-block;width:40px;height:6px;background:var(--line);border-radius:3px;margin-left:6px;vertical-align:middle}
.imp>i{display:block;height:100%;background:var(--acc);border-radius:3px}.rep{color:var(--mut);font-size:12px;display:inline-block}
pre{margin:0;white-space:pre-wrap;font:12px/1.4 ui-monospace,Consolas,monospace}
</style></head><body><main>
<header><h1>LIHME run monitor</h1><span id="status"></span><span id="model" class="mut"></span>
<span id="elapsed" class="mut"></span><span id="eta" class="mut"></span></header>
<div class="card"><h2>Progress</h2>
<div>Turns consolidated <span id="tp"></span></div><div class="bar"><div id="tbar"></div></div>
<div>Sessions done <span id="sp"></span></div><div class="bar"><div id="sbar"></div></div></div>
<div class="grid card" id="counters"></div>
<div class="card"><h2>Memory tree <label class="mut" style="text-transform:none;letter-spacing:0;font-weight:400">
<input type="checkbox" id="showold"> show retired</label></h2><div id="tree"></div></div>
<div class="card"><h2>Latest facts</h2><table><thead><tr><th>Entity</th><th>Attribute</th><th>Value</th><th>Statement</th></tr></thead><tbody id="facts"></tbody></table></div>
<div class="card"><h2>Activity</h2><table><thead><tr><th>At</th><th>Kind</th><th>Summary</th></tr></thead><tbody id="activity"></tbody></table></div>
<div class="card"><h2>Score history</h2><table><thead><tr><th>Run</th><th>Status</th><th>Matched</th><th>Labels</th><th>Model</th></tr></thead><tbody id="runs"></tbody></table>
<h2 style="margin-top:12px">Eval log attempts</h2><table><tbody id="attempts"></tbody></table></div>
<div class="card"><h2>Current work</h2><pre id="ledger"></pre></div>
<div class="mut" id="note"></div>
</main><script>
const $ = id => document.getElementById(id);
function el(tag, text, cls){const e=document.createElement(tag);if(text!==undefined&&text!==null)e.textContent=String(text);if(cls)e.className=cls;return e}
function fill(tbody, rows, cls){tbody.replaceChildren(...rows.map(r=>{const tr=document.createElement('tr');if(cls&&cls(r))tr.className=cls(r);r.cells.forEach(c=>tr.appendChild(el('td',c)));return tr}))}
function dur(s){if(s==null)return '';const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+'h ':'')+m+'m '+(s%60)+'s'}
function pct(a,b){return b?Math.min(100,100*a/b)+'%':'0%'}
function render(d){
  const m=d.manifest||{}, db=d.db||{}, t=d.timing||{}, notes=[];
  const st=$('status');st.textContent=m.status||'no run';st.className=m.status==='done'?'ok':m.status==='failed'?'bad':'';
  $('model').textContent=m.model||'';
  $('elapsed').textContent=t.elapsed_s!=null?'elapsed '+dur(t.elapsed_s):'';
  $('eta').textContent=t.eta_s!=null?'ETA '+dur(t.eta_s)+' ('+t.turns_per_min+' turns/min)':'';
  if(m.unavailable)notes.push('manifest: '+m.unavailable);
  if(db.unavailable)notes.push('db: '+db.unavailable);
  $('tp').textContent=(db.turns_done??0)+' / '+(db.turns_total??0);
  $('sp').textContent=(db.sessions_done??0)+' / '+(db.sessions_total??0);
  $('tbar').style.width=pct(db.turns_done,db.turns_total);$('sbar').style.width=pct(db.sessions_done,db.sessions_total);
  const k=db.by_kind||{}, n=(...ks)=>ks.reduce((a,x)=>a+(k[x]||0),0);
  const cs=[['Active facts',db.facts_active??0],['Adds',n('reconcile.add')],['Updates',n('reconcile.update')],
    ['Drops',n('extract.drop')],['Skips',n('consolidate.skip','consolidate.session_error')]];
  $('counters').replaceChildren(...cs.map(([l,v])=>{const c=el('div');c.append(el('div',v,'num'),el('div',l,'mut'));return c}));
  fill($('facts'),(db.facts||[]).map(f=>({cells:[f.entity,f.attribute,f.value,f.statement]})));
  fill($('activity'),(db.activity||[]).map(a=>({kind:a.kind,cells:[a.at,a.kind,a.summary]})),r=>r.kind==='extract.drop'?'drop':'');
  const h=d.history||{};if(h.unavailable)notes.push('history: '+h.unavailable);
  fill($('runs'),(h.runs||[]).map(r=>({cells:[r.started_at,r.status,r.matched!=null?r.matched+'/'+r.expected:'-',r.label_agreement??'-',r.model]})));
  fill($('attempts'),(h.attempts||[]).map(a=>({cells:['#'+a.attempt+' '+a.date,a.title,a.replay||'']})));
  const l=d.ledger||{};if(l.unavailable)notes.push('ledger: '+l.unavailable);
  $('ledger').textContent=(l.lines||[]).join('\n');
  $('note').textContent=notes.join(' | ');
}
const open_=new Set(), seen=new Set(); let treeData=null, fresh=new Set(), freshAt=0;
function allFacts(n,out){n.facts.forEach(f=>out.push(f.id));n.children.forEach(c=>allFacts(c,out));return out}
function factEl(f){
  const d=el('div',null,'fact'+(f.status==='retired'?' old':'')+(fresh.has(f.id)?' new':''));
  d.append(el('span',f.entity+' . '+f.attribute+' = '+f.value));
  const b=el('span',null,'imp'),i=document.createElement('i');i.style.width=Math.round(100*(f.importance||0))+'%';b.appendChild(i);b.title='importance '+f.importance;d.appendChild(b);
  if(f.status==='retired'&&f.replaced_by)d.appendChild(el('span',' replaced by #'+f.replaced_by,'rep'));
  d.title='#'+f.id+' '+f.status+' by '+f.created_by+' '+f.created_at+'\n'+f.statement;return d}
function nodeEl(n,depth){
  const det=document.createElement('details'),sum=el('summary',n.label);sum.appendChild(el('span',' ('+n.count+')','cnt'));det.appendChild(sum);
  const key=String(n.id);
  if(!seen.has(key)&&depth===0)open_.add(key);
  seen.add(key);det.open=open_.has(key);
  det.addEventListener('toggle',()=>{det.open?open_.add(key):open_.delete(key)});
  const old=$('showold').checked;
  n.facts.filter(f=>old||f.status==='active').forEach(f=>det.appendChild(factEl(f)));
  n.children.forEach(c=>det.appendChild(nodeEl(c,depth+1)));return det}
function renderTree(){
  if(!treeData)return;const t=$('tree');
  if(treeData.unavailable){t.textContent='tree unavailable: '+treeData.unavailable;return}
  if(Date.now()-freshAt>6000)fresh=new Set();
  t.replaceChildren(...treeData.roots.map(r=>nodeEl(r,0)))}
function onTree(d){
  if(!d.unavailable&&treeData&&!treeData.unavailable){
    const prev=new Set(),ids=[];treeData.roots.forEach(r=>allFacts(r,[]).forEach(i=>prev.add(i)));d.roots.forEach(r=>allFacts(r,ids));
    const add=ids.filter(i=>!prev.has(i));if(add.length){fresh=new Set(add);freshAt=Date.now()}}
  treeData=d;renderTree()}
$('showold').addEventListener('change',renderTree);
async function tick2(){try{onTree(await (await fetch('/tree.json',{cache:'no-store'})).json())}catch(e){}}
async function tick(){try{const r=await fetch('/status.json',{cache:'no-store'});render(await r.json())}catch(e){$('note').textContent='monitor unreachable: '+e}}
tick();tick2();setInterval(tick,3000);setInterval(tick2,3000);
</script></body></html>
"""
