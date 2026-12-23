"""crispz-studio - UI/static assets (pure strings, no logic).

Pulled out of app.py to lighten the main file:
  - ASSET_BROWSER_HTML : the Asset Browser's SPA (dropped into the output folder).
  - CZ_JS              : the JS injected on load (the dark theme + a style preview on hover).
  - FOOOCUS_CSS        : the interface's CSS (Fooocus-style).

"""

ASSET_BROWSER_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>crispz-studio - Asset Browser</title>
<style>
:root{--bg:#0b1018;--panel:#1a2233;--line:#2a3346;--fg:#e6ebf2;--mut:#8b98ad}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font-family:system-ui,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:#0b1018ee;backdrop-filter:blur(6px);
padding:10px 14px;display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600}
input,button,select{background:#141b29;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:7px 10px;font-size:13px}
button{cursor:pointer}#count{color:var(--mut);font-size:12px}
#grid{flex:1;min-width:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;padding:12px}
#wrap{display:flex;align-items:flex-start}
#folders{width:190px;flex:0 0 190px;padding:8px;border-right:1px solid var(--line);
position:sticky;top:53px;max-height:calc(100vh - 53px);overflow:auto}
#folders .f{display:flex;justify-content:space-between;align-items:center;gap:6px;padding:6px 8px;
border-radius:6px;cursor:pointer;font-size:13px}
#folders .f:hover{background:#1c2740}#folders .f.active{background:#3b4356}
#folders .f.hidden-f{opacity:.55}
#folders .f .cnt{color:var(--mut);font-size:11px;margin-right:4px}
#folders .f .hb{display:none;background:#5a2230;border:1px solid #7a2e40;color:#fff;border-radius:4px;
font-size:10px;padding:1px 6px;cursor:pointer}
#folders .f:hover .hb{display:inline-block}
#hiddenbtn.on{background:#3b4356;border-color:#5d6884}
.src.active{background:#7a5cff2b;border-color:#7a5cff;color:#fff}
.cell.ph{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;
padding:8px;background:#141b29;animation:none}
.cell.ph .ic{font-size:30px;opacity:.5;margin-bottom:6px}
.cell.ph .n{font-size:11px;color:#cfd8e6;word-break:break-word;line-height:1.25}
@keyframes cz-shim{0%{background-position:200% 0}100%{background-position:-200% 0}}
.cell{position:relative;aspect-ratio:1;border-radius:8px;overflow:hidden;cursor:zoom-in;border:1px solid var(--line);
background:#11182a linear-gradient(100deg,#11182a 30%,#1c2740 50%,#11182a 70%);background-size:200% 100%;animation:cz-shim 1.3s linear infinite}
.cell.loaded{animation:none;background:#11182a}
.cell img{width:100%;height:100%;object-fit:cover;display:block;opacity:0;transition:opacity .35s,transform .15s}
.cell img.loaded{opacity:1}
.cell:hover img{transform:scale(1.04)}
.cell .cap{position:absolute;left:0;right:0;bottom:0;font-size:10px;padding:3px 5px;color:#cfd8e6;
background:linear-gradient(transparent,#000b);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
body.blur .cell img{filter:blur(14px)}body.blur .cell:hover img{filter:none}
#lb{position:fixed;inset:0;background:#000d;z-index:10;display:none;grid-template-columns:1fr 340px}
#lb.open{display:grid}
#lbimg{display:flex;align-items:center;justify-content:center;padding:16px;min-width:0}
#lbimg img{max-width:100%;max-height:96vh;object-fit:contain}
#side{background:var(--panel);border-left:1px solid var(--line);padding:16px;overflow:auto;font-size:13px}
#side h3{margin:.2em 0 .4em;font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
#side .v{margin:0 0 10px;word-break:break-word;white-space:pre-wrap}
#side button{margin:4px 6px 4px 0}
.ex{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin-top:6px}
.ex img{width:100%;border-radius:4px;display:block;background:#11182a}
.nav{position:fixed;top:50%;transform:translateY(-50%);font-size:40px;color:#fff;cursor:pointer;
user-select:none;padding:0 14px;opacity:.7}.nav:hover{opacity:1}#prev{left:0}#next{right:344px}
#close{position:fixed;top:10px;right:352px;font-size:30px;color:#fff;cursor:pointer;z-index:11}
.ex img{cursor:zoom-in;transition:transform .12s}.ex img:hover{transform:scale(1.05)}
.ex .exv{position:relative}.ex .exv span{position:absolute;right:4px;bottom:4px;background:#000a;color:#fff;
font-size:11px;padding:1px 5px;border-radius:3px;pointer-events:none}
#exvid{max-width:100%;max-height:100%;display:none;background:#000}
/* CivitAI fetch status (bar + phase) in the side panel */
.cvstatus{margin:8px 0;padding:10px;border:1px solid var(--line);border-radius:8px;background:#141b29}
.cvstatus .lbl{display:flex;align-items:center;gap:8px;font-size:12px;color:#cfd8e6}
.cvstatus.err .lbl{color:#ff9db0}.cvstatus.ok .lbl{color:#8fe0a5}
.spin{width:14px;height:14px;border:2px solid #3a6ea5;border-top-color:transparent;border-radius:50%;
display:inline-block;animation:cvspin .7s linear infinite;flex:0 0 auto}
@keyframes cvspin{to{transform:rotate(360deg)}}
.cvbar{height:6px;margin-top:8px;border-radius:4px;background:#0e1626;overflow:hidden}
.cvbar>i{display:block;height:100%;background:linear-gradient(90deg,#3a6ea5,#6aa6e0);width:0;
border-radius:4px;transition:width .25s}
.cvbar.indet>i{width:35%;animation:cvindet 1.1s ease-in-out infinite}
@keyframes cvindet{0%{margin-left:-35%}100%{margin-left:100%}}
button:disabled{opacity:.6;cursor:default}
/* The "new version available" badge on the model cards + the batch toast */
.cell .upd{position:absolute;top:6px;left:6px;z-index:2;font-size:10px;font-weight:600;
padding:2px 6px;border-radius:6px;background:#7a4a12ee;color:#ffd27a;border:1px solid #b6803a;
pointer-events:none}
.cell.ph .upd{position:absolute}
#batchstatus{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);z-index:30;
display:none;max-width:80vw;padding:10px 16px;border-radius:10px;
background:#141b29;border:1px solid var(--line);color:#cfd8e6;font-size:13px;
box-shadow:0 6px 24px #000a}
#batchstatus.ok{color:#8fe0a5;border-color:#2f6b45}#batchstatus.err{color:#ff9db0;border-color:#7a2e40}
#batchstatus .spin{margin-right:8px;vertical-align:-2px}
/* Example viewer (full size + prompt), on top of the lightbox */
#exlb{position:fixed;inset:0;background:#000e;z-index:20;display:none;
grid-template-columns:1fr 360px}#exlb.open{display:grid}
#eximg{display:flex;align-items:center;justify-content:center;padding:16px;min-width:0}
#eximg img{max-width:100%;max-height:96vh;object-fit:contain;border-radius:6px}
#exside{background:var(--panel);border-left:1px solid var(--line);padding:16px;overflow:auto;font-size:13px}
#exside h3{margin:.2em 0 .4em;font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
#exside .v{margin:0 0 10px;word-break:break-word;white-space:pre-wrap;line-height:1.4}
#exclose{position:fixed;top:10px;right:372px;font-size:30px;color:#fff;cursor:pointer;z-index:21}
#exlb .nav{z-index:21}#exprev{left:0}#exnext{right:364px}
#excount{color:var(--mut);font-size:12px;margin-bottom:8px}
</style></head><body>
<header><h1>🖼️ crispz-studio</h1>
<input id="q" placeholder="Search metadata (prompt, style, model, seed, sampler...)" style="flex:1;min-width:160px">
<button class="src active" data-s="outputs">Outputs</button>
<button class="src" data-s="loras">LoRAs</button>
<button class="src" data-s="models">Models</button>
<button id="hiddenbtn" title="Show hidden folders">Hidden</button>
<button id="blurbtn">Blur</button>
<button id="fetchall" title="Fetch missing CivitAI info for every model in this tab" style="display:none">🔄 Fetch all missing</button>
<button id="rebuildthumbs" title="Force-regenerate every thumbnail of this tab (parallel)">🖼 Rebuild ALL thumbnails (force)</button>
<span id="count"></span></header>
<div id="wrap"><aside id="folders"></aside><div id="grid"></div></div>
<div id="lb"><span id="close">&times;</span><span class="nav" id="prev">&#10094;</span>
<span class="nav" id="next">&#10095;</span><div id="lbimg"><img id="big"></div>
<div id="side"></div></div>
<div id="exlb"><span id="exclose">&times;</span><span class="nav" id="exprev">&#10094;</span>
<span class="nav" id="exnext">&#10095;</span><div id="eximg"><img id="exbig"><video id="exvid" controls autoplay loop muted playsinline></video></div>
<div id="exside"></div></div>
<script>
let DATA=[],VIEW=[],cur=0,EX=[],excur=0;
var CZ_BATCH=("__CZ_BATCH__"==="1");   // the "Fetch all missing" button (injected by the server)
// Cache busting: after a rebuild the thumbnails keep the SAME url -> the browser would
// serve the old ones. A token is appended to force the reload.
var _bust=0;
function _bustUrl(u){return _bust?(u+(u.indexOf('?')<0?'?b=':'&b=')+_bust):u;}
const grid=document.getElementById('grid'),lb=document.getElementById('lb'),big=document.getElementById('big'),
side=document.getElementById('side'),q=document.getElementById('q'),cnt=document.getElementById('count'),
folders=document.getElementById('folders'),
exlb=document.getElementById('exlb'),exbig=document.getElementById('exbig'),exvid=document.getElementById('exvid'),exside=document.getElementById('exside');
function esc(s){return (s==null?'':String(s)).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function render(){grid.innerHTML='';VIEW.forEach((e,i)=>{const c=document.createElement('div');
const label=e.name||e.file;const hasImg=!!(e.thumb||e.img)||curSource==='outputs';
if(!hasImg){c.className='cell ph loaded';
c.innerHTML='<div class="ic">'+(e.mode==='lora'?'🧩':'📦')+'</div><div class="n">'+esc(label)+'</div>';
if(e.update)c.innerHTML+='<div class="upd" title="Newer version on CivitAI'+(e.latest?': '+esc(e.latest):'')+'">⚠ update</div>';
c.onclick=()=>open(i);grid.appendChild(c);return;}
c.className='cell';
const im=document.createElement('img');im.loading='lazy';
const thumb=encodeURI(e.thumb||e.img||e.file),full=encodeURI(e.img||e.file);let tries=12;
im.onload=function(){im.classList.add('loaded');c.classList.add('loaded');};
im.onerror=function(){if(thumb!==full&&tries>0){tries--;
setTimeout(function(){im.src=thumb+(thumb.indexOf('?')<0?'?r=':'&r=')+Date.now();},2500);}
else{im.onerror=null;im.src=_bustUrl(full);}};
im.src=_bustUrl(thumb);
const cap=document.createElement('div');cap.className='cap';cap.textContent=label;
c.appendChild(im);c.appendChild(cap);
if(e.update){var ub=document.createElement('div');ub.className='upd';ub.textContent='⚠ update';
ub.title='Newer version on CivitAI'+(e.latest?': '+e.latest:'');c.appendChild(ub);}
c.onclick=()=>open(i);grid.appendChild(c);});
cnt.textContent=VIEW.length+' / '+DATA.length;}
function hay(e){return (e.file+' '+(e.prompt||'')+' '+(e.negative||'')+' '+(e.mode||'')+' '+
(e.seed||'')+' '+(e.steps||'')+' '+(e.guidance||'')+' '+(e.size||'')+' '+(e.model||'')+' '+
((e.loras||[]).join(' '))+' '+((e.styles||[]).join(' '))+' '+(e.sampler||'')+' '+(e.day||'')).toLowerCase();}
function filter(){const s=q.value.toLowerCase().trim();
VIEW=DATA.filter(function(e){const d=e.day||'(root)';
if(!showHidden&&hidden.has(d))return false;
if(curFolder&&d!==curFolder)return false;
if(s&&!hay(e).includes(s))return false;return true;});render();}
function open(i){cur=i;const e=VIEW[i];const isOut=curSource==='outputs';
const imgUrl=e.img||(isOut?e.file:'');
if(imgUrl){big.style.display='';big.src=encodeURI(imgUrl);}else{big.style.display='none';}
let h='';
if(e.name&&e.name!==e.file)h+='<h3>Name</h3><div class="v">'+esc(e.name)+'</div>';
h+='<h3>'+(isOut?'Prompt':'Trigger words')+'</h3><div class="v">'+esc(e.prompt||'(none)')+'</div>';
if(e.negative)h+='<h3>Negative</h3><div class="v">'+esc(e.negative)+'</div>';
h+='<h3>Info</h3><div class="v">';
['mode','seed','steps','guidance','size','model','sampler','day','date'].forEach(k=>{if(e[k]!=null&&e[k]!=='')h+=k+': '+esc(e[k])+'\n';});
if(e.styles&&e.styles.length)h+='styles: '+esc(e.styles.join(', '))+'\n';
if(e.loras&&e.loras.length)h+='loras: '+esc(e.loras.join(', '))+'\n';
h+='file: '+esc(e.file)+'</div>';
h+='<button onclick="cp(\''+'prompt'+'\')">Copy '+(isOut?'prompt':'triggers')+'</button>';
h+='<button onclick="cp(\''+'all'+'\')">Copy all</button>';
if(isOut){h+='<a href="'+encodeURI(e.file)+'" download="'+esc(e.file.split('/').pop())+'" style="margin-left:6px;color:#9fb3d6">Download</a>';
h+='<button onclick="delAsset()" style="margin-left:6px;background:#5a2230;border-color:#7a2e40">Delete</button>';}
else{if(e.update)h+='<div class="v" style="color:#ffd27a;margin-bottom:8px">⚠️ Newer version on CivitAI'+(e.latest?': '+esc(e.latest):'')+'</div>';
if(e.reco&&(e.reco.steps!=null||e.reco.guidance!=null||e.reco.sampler)){
h+='<h3>Community settings <span style="color:var(--mut);font-weight:400">('+(e.reco.n||'?')+' images)</span></h3><div class="v">'+
[e.reco.steps!=null?('steps: '+e.reco.steps):null, e.reco.guidance!=null?('CFG: '+e.reco.guidance):null,
 e.reco.sampler?('sampler: '+esc(e.reco.sampler)):null, e.reco.size?('size: '+esc(e.reco.size)):null]
.filter(Boolean).join('\n')+'</div>';}
h+='<button id="cvbtn" onclick="civitaiFetch()" style="margin-left:6px;background:#274b6d;border-color:#3a6ea5">🔎 Fetch from CivitAI</button>';
if(e.civitai)h+='<a href="'+encodeURI(e.civitai)+'" target="_blank" style="margin-left:6px;color:#9fb3d6">CivitAI page</a>';
EX=(e.examples||[]).map(function(x){return (typeof x==='string')?{url:x,prompt:''}:x;}).filter(function(x){return x&&x.url;});
if(EX.length){h+='<h3>Examples <span style="color:var(--mut);font-weight:400">(click to enlarge)</span></h3><div class="ex">'+
EX.map(function(x,ix){var im='<img loading="lazy" src="'+encodeURI(x.url)+'" onclick="exOpen('+ix+')" title="'+esc((x.prompt||'').slice(0,140))+'">';
return x.video?'<div class="exv">'+im+'<span>&#9654; video</span></div>':im;}).join('')+'</div>';}}
side.innerHTML=h;lb.classList.add('open');}
function cp(what){const e=VIEW[cur];let t=e.prompt||'';if(what==='all')t=JSON.stringify(e,null,2);
navigator.clipboard.writeText(t).catch(()=>{});}
// The folder this browser is showing, read off its own URL: the page is served at
// /gradio_api/file=<output folder>/index.html. delete_asset resolves the file against the
// folder it is GIVEN and falls back to the one from config.txt -- the wrong folder as soon
// as the output folder is changed in the UI, which answered 'not found' while the card
// disappeared anyway, so the image came back on the next refresh.
function abRoot(){const m=decodeURIComponent(location.pathname).match(/file=(.*)\/[^\/]*$/);
return m?m[1]:'';}
async function delAsset(){const e=VIEW[cur];if(!e||!confirm('Delete '+e.file+' ?'))return;
try{const res=await gcall('delete_asset',[e.file,abRoot()]);
// The answer is checked: silently dropping the card on a failure is what made this look
// like it worked.
if(res!=='deleted'){alert('Delete failed: '+(res||'no answer from the app'));return;}
DATA=DATA.filter(x=>x.file!==e.file);close();filter();}catch(err){alert('Delete failed: '+err);}}
// Generic call to a Gradio endpoint (POST event_id -> GET stream -> first output)
async function gcall(name,data){
const r=await fetch('/gradio_api/call/'+name,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({data:data})});const j=await r.json();const eid=j.event_id||j.hash;if(!eid)return null;
const t=await (await fetch('/gradio_api/call/'+name+'/'+eid)).text();
const m=t.match(/data:\s*(\[[\s\S]*?\])/);if(m){try{return JSON.parse(m[1])[0];}catch(_){}}return null;}
function _sleep(ms){return new Promise(function(r){setTimeout(r,ms);});}
function cvBar(frac){var pct=(frac==null?'':(Math.max(0,Math.min(1,frac))*100).toFixed(0)+'%');
return '<div class="cvbar'+(frac==null?' indet':'')+'"><i style="width:'+pct+'"></i></div>';}
function cvStatus(text,frac,cls,spin){var s=document.getElementById('cvstatus');
if(!s){s=document.createElement('div');s.id='cvstatus';side.appendChild(s);}
s.className='cvstatus'+(cls?' '+cls:'');
s.innerHTML='<div class="lbl">'+(spin?'<span class="spin"></span>':'')+'<span>'+esc(text)+'</span></div>'+
(cls?'':cvBar(frac));return s;}
async function civitaiFetch(){const e=VIEW[cur];if(!e)return;
const btn=document.getElementById('cvbtn');if(btn)btn.disabled=true;
cvStatus('Starting…',null,'',true);
try{const key=await gcall('civitai_fetch',[e.file, e.mode==='lora'?'loras':'models']);
if(!key||(''+key).indexOf('error:')===0)throw new Error(key||'no job started');
var st=null;
for(var i=0;i<1200;i++){var raw=await gcall('job_progress',[key]);
st=(typeof raw==='string')?(function(){try{return JSON.parse(raw);}catch(_){return null;}})():raw;
if(st){cvStatus(st.text||st.phase||'Working…',(st.frac==null?null:st.frac),'',true);
if(st.done)break;}
await _sleep(400);}
var ok=!!(st&&st.ok),msg=(st&&(st.message||st.text))||'done';
cvStatus((ok?'✅ ':'⚠️ ')+msg,null,ok?'ok':'err',false);
if(ok)setTimeout(function(){close();loadSource(curSource);},1000);
}catch(err){cvStatus('⚠️ CivitAI fetch failed: '+err,null,'err',false);}
finally{if(btn)btn.disabled=false;}}
// --- Batch: fetch every CivitAI info missing from the current tab ---
function batchStatus(html,cls){var s=document.getElementById('batchstatus');
if(!s){s=document.createElement('div');s.id='batchstatus';document.body.appendChild(s);}
s.className=(cls||'');s.innerHTML=html||'';s.style.display=html?'block':'none';return s;}
async function fetchAll(){var src=curSource;if(src!=='loras'&&src!=='models')return;
var btn=document.getElementById('fetchall');if(btn)btn.disabled=true;
batchStatus('<span class="spin"></span>Starting batch…');
try{var key=await gcall('civitai_fetch_all',[src]);
if(!key||(''+key).indexOf('error:')===0)throw new Error(key||'batch not started');
var st=null;
for(var k=0;k<200000;k++){var raw=await gcall('job_progress',[key]);
st=(typeof raw==='string')?(function(){try{return JSON.parse(raw);}catch(_){return null;}})():raw;
if(st){var c=(st.n?(' '+(st.i||0)+'/'+st.n):'');
batchStatus('<span class="spin"></span>Batch'+c+' — '+esc(st.text||'working…'));
if(st.done)break;}
await _sleep(500);}
var sm=(st&&st.summary)||{};
batchStatus('✅ Batch done: '+(sm.enriched||0)+' enriched · '+(sm.updated||0)+' with newer version · '+
(sm.skipped||0)+' skipped · '+(sm.failed||0)+' failed',(st&&st.ok)?'ok':'err');
loadSource(src);setTimeout(function(){batchStatus('');},7000);
}catch(err){batchStatus('⚠️ Batch failed: '+esc(''+err),'err');}
finally{if(btn)btn.disabled=false;}}
// --- Force-rebuild EVERY thumbnail of the current tab (parallel, in the background) ---
async function rebuildThumbs(){var src=curSource;
if(!confirm('Force-rebuild every thumbnail of the "'+src+'" tab?\nExisting thumbnails are regenerated from scratch.'))return;
var btn=document.getElementById('rebuildthumbs');if(btn)btn.disabled=true;
batchStatus('<span class="spin"></span>Scanning '+esc(src)+'…');
try{var key=await gcall('thumbs_rebuild',[src]);
if(!key||(''+key).indexOf('error:')===0)throw new Error(key||'rebuild not started');
var st=null;
for(var k=0;k<200000;k++){var raw=await gcall('job_progress',[key]);
st=(typeof raw==='string')?(function(){try{return JSON.parse(raw);}catch(_){return null;}})():raw;
if(st){var c=(st.n?(' '+(st.i||0)+'/'+st.n):'');
batchStatus('<span class="spin"></span>Thumbnails'+c+' — '+esc(st.text||'working…'));
if(st.done)break;}
await _sleep(500);}
var sm=(st&&st.summary)||{};
batchStatus((st&&st.ok?'✅ ':'⚠️ ')+'Thumbnails: '+(sm.made||0)+' rebuilt · '+(sm.failed||0)+' failed'+
(sm.total!=null?(' · '+sm.total+' total'):''),(st&&st.ok)?'ok':'err');
_bust=Date.now();loadSource(src);setTimeout(function(){batchStatus('');},7000);
}catch(err){batchStatus('⚠️ Rebuild failed: '+esc(''+err),'err');}
finally{if(btn)btn.disabled=false;}}
// --- Example viewer (full size + prompt + navigation) ---
// A video example (the Wan / LTX LoRAs): the grid shows its poster frame, the lightbox
// plays the mp4.
function exStop(){exvid.pause();exvid.removeAttribute('src');exvid.load();exvid.style.display='none';}
function exRender(){var x=EX[excur];if(!x)return;
if(x.video){exbig.style.display='none';exvid.poster=encodeURI(x.url);exvid.src=encodeURI(x.video);exvid.style.display='block';}
else{exStop();exbig.style.display='';exbig.src=encodeURI(x.url);}
var h='<div id="excount">'+(excur+1)+' / '+EX.length+'</div>';
h+='<h3>Prompt</h3><div class="v">'+(x.prompt?esc(x.prompt):
'<span style="color:var(--mut)">(the uploader did not publish the generation parameters for this image)</span>')+'</div>';
if(x.width&&x.height)h+='<h3>Size</h3><div class="v">'+esc(x.width)+' × '+esc(x.height)+'</div>';
h+='<button onclick="exCopy()">Copy prompt</button>';
h+='<a href="'+encodeURI(x.video||x.url)+'" target="_blank" style="margin-left:6px;color:#9fb3d6">'+(x.video?'Open video':'Open image')+'</a>';
exside.innerHTML=h;}
function exOpen(ix){if(!EX.length)return;excur=(ix+EX.length)%EX.length;exRender();exlb.classList.add('open');}
function exClose(){exlb.classList.remove('open');exStop();}
function exNav(d){if(!EX.length)return;excur=(excur+d+EX.length)%EX.length;exRender();}
function exCopy(){var x=EX[excur];if(x)navigator.clipboard.writeText(x.prompt||'').catch(function(){});}
document.getElementById('exclose').onclick=exClose;
document.getElementById('exprev').onclick=function(){exNav(-1);};
document.getElementById('exnext').onclick=function(){exNav(1);};
exlb.onclick=function(ev){if(ev.target===exlb||ev.target===exbig.parentNode)exClose();};
function close(){lb.classList.remove('open');}
document.getElementById('close').onclick=close;
document.getElementById('prev').onclick=()=>open((cur-1+VIEW.length)%VIEW.length);
document.getElementById('next').onclick=()=>open((cur+1)%VIEW.length);
lb.onclick=ev=>{if(ev.target===lb||ev.target===big.parentNode)close();};
document.addEventListener('keydown',ev=>{
if(exlb.classList.contains('open')){if(ev.key==='Escape')exClose();
if(ev.key==='ArrowLeft')exNav(-1);if(ev.key==='ArrowRight')exNav(1);return;}
if(!lb.classList.contains('open'))return;
if(ev.key==='Escape')close();if(ev.key==='ArrowLeft')document.getElementById('prev').click();
if(ev.key==='ArrowRight')document.getElementById('next').click();});
q.oninput=function(){var had=_searching;_searching=!!q.value.trim();
if(curSource==='outputs'&&_searching&&!_allLoaded){_ensureAll().then(filter);return;}
if(curSource==='outputs'&&had&&!_searching){showDay(curFolder);return;}
filter();};
document.getElementById('blurbtn').onclick=()=>document.body.classList.toggle('blur');
document.getElementById('fetchall').onclick=fetchAll;
document.getElementById('rebuildthumbs').onclick=rebuildThumbs;
function _today(){const d=new Date(),m=String(d.getMonth()+1).padStart(2,'0'),da=String(d.getDate()).padStart(2,'0');return d.getFullYear()+'-'+m+'-'+da;}
// --- Sub-folders (sidebar) + hide, persisted in localStorage ---
let curFolder='',showHidden=false,_folderUserSet=false,curSource='outputs',hidden=new Set();
try{hidden=new Set(JSON.parse(localStorage.getItem('cz_ab_hidden')||'[]'));}catch(e){}
function saveHidden(){try{localStorage.setItem('cz_ab_hidden',JSON.stringify([...hidden]));}catch(e){}}
function renderFolders(){const c={};DATA.forEach(function(e){const d=e.day||'(root)';c[d]=(c[d]||0)+1;});
const names=Object.keys(c).sort().reverse();
if(!_folderUserSet&&!curFolder&&names.indexOf(_today())>=0)curFolder=_today();
let h='<div class="f'+(curFolder===''?' active':'')+'" data-f=""><span>All</span><span class="cnt">'+DATA.length+'</span></div>';
names.forEach(function(d){const isH=hidden.has(d);if(isH&&!showHidden)return;
h+='<div class="f'+(curFolder===d?' active':'')+(isH?' hidden-f':'')+'" data-f="'+esc(d)+'">'+
'<span>'+esc(d)+'</span><span><span class="cnt">'+c[d]+'</span>'+
'<button class="hb" data-h="'+esc(d)+'">'+(isH?'show':'hide')+'</button></span></div>';});
folders.innerHTML=h;}
function _isOut(){return curSource==='outputs';}
folders.onclick=function(ev){const hb=ev.target.closest('.hb');
if(hb){const d=hb.getAttribute('data-h');if(hidden.has(d))hidden.delete(d);else hidden.add(d);saveHidden();
if(curFolder===d&&hidden.has(d)&&!showHidden)curFolder='';
if(_isOut()){showDay(curFolder);return;}renderFolders();filter();return;}
const f=ev.target.closest('.f');if(!f)return;curFolder=f.getAttribute('data-f')||'';_folderUserSet=true;
if(_isOut()){showDay(curFolder);return;}
renderFolders();filter();};
document.getElementById('hiddenbtn').onclick=function(){showHidden=!showHidden;
this.classList.toggle('on',showHidden);
if(_isOut()){renderDays();filter();return;}renderFolders();filter();};
var _gen='',_focus='';var _srcUrls={outputs:'_index/manifest.json',loras:'_index/loras.json',models:'_index/models.json'};
// --- Outputs: a per-DAY index (Fooocus style) --------------------------------
// _index/days.json = a {date,count} list (a few KB) -> the page opens straight away.
// A day's manifest is only loaded when that day is shown. Search, on the other hand,
// needs EVERYTHING: the days are then loaded in the background (cached in memory).
var DAYS=[],_dayCache={},_allLoaded=false,_searching=false;
function _dayUrl(day){return (day==='(root)'?'':encodeURIComponent(day)+'/')+'manifest.json';}
function _fetchDay(day){if(_dayCache[day])return Promise.resolve(_dayCache[day]);
return fetch(_dayUrl(day)+'?t='+Date.now()).then(function(r){return r.ok?r.json():null;})
.then(function(m){var imgs=(m&&m.images)||[];_dayCache[day]=imgs;return imgs;})
.catch(function(){_dayCache[day]=[];return [];});}
function _tryFocus(){if(!_focus)return;curFolder='';_folderUserSet=true;renderFolders();filter();
var ix=-1;for(var k=0;k<VIEW.length;k++){if(VIEW[k].file===_focus||VIEW[k].name===_focus){ix=k;break;}}
if(ix>=0){open(ix);_focus='';}}
function _apply(m){DATA=m.images||[];if(m.blur)document.body.classList.add('blur');renderFolders();filter();
if(!DATA.length&&m&&m.building){grid.innerHTML='<p style="padding:20px;color:#8b98ad">Indexing your output folder… '+
'(first run — can take ~30 s for large folders; it will fill in automatically)</p>';}}
// The sidebar is built from days.json (not from DATA) when the Outputs tab is open.
function renderDays(){var h='<div class="f'+(curFolder===''?' active':'')+'" data-f=""><span>All</span>'+
'<span class="cnt">'+DAYS.reduce(function(a,d){return a+(d.count||0);},0)+'</span></div>';
DAYS.forEach(function(d){var isH=hidden.has(d.date);if(isH&&!showHidden)return;
h+='<div class="f'+(curFolder===d.date?' active':'')+(isH?' hidden-f':'')+'" data-f="'+esc(d.date)+'">'+
'<span>'+esc(d.date)+'</span><span><span class="cnt">'+d.count+'</span>'+
'<button class="hb" data-h="'+esc(d.date)+'">'+(isH?'show':'hide')+'</button></span></div>';});
folders.innerHTML=h;}
// Shows one day (or everything, when searching / in the All view)
function showDay(day){curFolder=day||'';renderDays();
if(_searching||curFolder===''){return _ensureAll().then(function(){filter();});}
return _fetchDay(curFolder).then(function(imgs){DATA=imgs;filter();_tryFocus();});}
// Loads EVERY day (a global search or the All view), progressively.
function _ensureAll(){if(_allLoaded)return Promise.resolve();
grid.innerHTML='<p style="padding:20px;color:#8b98ad">Loading all days…</p>';
return Promise.all(DAYS.map(function(d){return _fetchDay(d.date);})).then(function(lists){
DATA=[].concat.apply([],lists);_allLoaded=true;});}
function loadOutputs(){
return fetch('_index/'+'days.json?t='+Date.now()).then(function(r){return r.ok?r.json():null;})
.then(function(idx){
if(!idx||!idx.days||!idx.days.length){return _loadLegacy(6);}   // fallback: global manifest
DAYS=idx.days;_gen=idx.generated||'';if(idx.blur)document.body.classList.add('blur');
if(!_folderUserSet&&DAYS.length){var t=idx.today;
curFolder=(DAYS.some(function(d){return d.date===t;})?t:DAYS[0].date);}
renderDays();return showDay(curFolder);}).catch(function(){return _loadLegacy(6);});}
// Falls back on the old global manifest (an index not migrated yet).
function _loadLegacy(tries){return fetch('_index/manifest.json?t='+Date.now())
.then(function(r){if(!r.ok)throw 0;return r.json();})
.then(function(m){_gen=m.generated||'';_allLoaded=true;_apply(m);_tryFocus();})
.catch(function(){if(tries>0){grid.innerHTML='<p style="padding:20px;color:#8b98ad">Indexing…</p>';
setTimeout(function(){_loadLegacy(tries-1);},1200);}
else grid.innerHTML='<p style="padding:20px;color:#8b98ad">No index yet. Click Reindex in crispz-studio.</p>';});}
function loadSource(src){curSource=src;_folderUserSet=false;curFolder='';
[].slice.call(document.querySelectorAll('.src')).forEach(function(b){b.classList.toggle('active',b.getAttribute('data-s')===src);});
var _fa=document.getElementById('fetchall');
if(_fa)_fa.style.display=(CZ_BATCH&&(src==='loras'||src==='models'))?'':'none';
if(src==='outputs'){DAYS=[];_dayCache={};_allLoaded=false;return loadOutputs();}
fetch(_srcUrls[src]+'?t='+Date.now()).then(function(r){return r.ok?r.json():null;}).then(function(m){
if(m){_apply(m);_tryFocus();}
else{DATA=[];renderFolders();grid.innerHTML='<p style="padding:20px;color:#8b98ad">No '+src+' catalog yet (building in background). Reopen the Asset Browser in a few seconds.</p>';cnt.textContent='0 / 0';}});}
[].slice.call(document.querySelectorAll('.src')).forEach(function(b){b.onclick=function(){loadSource(b.getAttribute('data-s'));};});
// Refresh: days.json is tiny -> it can be polled for a long time at no cost.
function _poll(n){if(n<=0)return;setTimeout(function(){
fetch('_index/'+'days.json?t='+Date.now()).then(function(r){return r.ok?r.json():null;}).then(function(idx){
if(idx&&idx.generated&&idx.generated!==_gen&&curSource==='outputs'){_gen=idx.generated;DAYS=idx.days||[];
_dayCache={};_allLoaded=false;renderDays();showDay(curFolder);}_poll(n-1);}).catch(function(){_poll(n-1);});},3000);}
(function(){try{var u=new URL(location.href);var s=u.searchParams.get('src');
_focus=u.searchParams.get('focus')||'';
if(s&&_srcUrls[s]&&s!=='outputs'){loadSource(s);return;}}catch(e){}
loadOutputs().then(function(){_poll(200);});})();
</script></body></html>
"""


CZ_JS = """
() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'dark') {
    u.searchParams.set('__theme', 'dark'); window.location.replace(u.toString()); return;
  }
  const SAMPLES = __MAP__;

  // --- Style preview on hover ---
  let tip = null;
  const ensureTip = () => {
    if (!tip) { tip = document.createElement('div'); tip.className = 'cz-style-preview';
      tip.style.display = 'none'; tip.innerHTML = '<img>'; document.body.appendChild(tip); }
    return tip;
  };
  document.addEventListener('mouseover', (e) => {
    const lbl = e.target.closest && e.target.closest('#cz_styles label');
    if (!lbl) return;
    // The label shows a SHORT name; the style's real name is the checkbox's value.
    const box = lbl.querySelector('input');
    const name = ((box && box.name) || lbl.innerText || '').trim();
    if (lbl.title !== name) lbl.title = name;
    const url = SAMPLES[name];
    if (!url) return;
    const t = ensureTip(); const im = t.querySelector('img');
    im.onerror = () => { t.style.display = 'none'; };
    im.src = url; t.style.display = 'block';
  });
  document.addEventListener('mousemove', (e) => {
    if (tip && tip.style.display === 'block') {
      let x = e.clientX + 18, y = e.clientY + 18;
      if (x + 240 > window.innerWidth) x = e.clientX - 240;
      if (y + 240 > window.innerHeight) y = e.clientY - 240;
      tip.style.left = x + 'px'; tip.style.top = y + 'px';
    }
  });
  document.addEventListener('mouseout', (e) => {
    const lbl = e.target.closest && e.target.closest('#cz_styles label');
    if (lbl && tip) tip.style.display = 'none';
  });

  // --- The browser's spell-check off on the dropdown fields ---
  // A Gradio dropdown is an <input role="listbox"> carrying the CURRENT VALUE, which here
  // is a file name ('fatf-turbo-v1_000001500.safetensors'): the browser underlines it and
  // drops its suggestion bar ('ligne', 'light') right over the open list. role="listbox"
  // matches the closed lists and NOTHING else in this UI -- the prompts are <textarea>s
  // and keep their spell-check, which is what you want on prose.
  const noCorrect = (root) => {
    (root || document).querySelectorAll('input[role="listbox"]:not([spellcheck])')
      .forEach((i) => {
        i.setAttribute('spellcheck', 'false');
        // writingsuggestions is a SEPARATE feature from spellcheck: spellcheck only governs
        // the red underline and the right-click list, while this one is the floating bar of
        // word candidates Chrome/Edge pop over the caret -- which is what sat on top of the
        // open LoRA list. Measured on the running app: with spellcheck already false, the
        // input still reported writingSuggestions === 'true'. Set per field, not on <body>:
        // it inherits, and the prompt textareas keep both features, which is what you want
        // on prose.
        i.setAttribute('writingsuggestions', 'false');
        i.setAttribute('autocorrect', 'off');     // Safari / iOS
        i.setAttribute('autocapitalize', 'off');
        i.setAttribute('autocomplete', 'off');    // and the browser's own autofill popup
      });
  };
  noCorrect();
  // Gradio mounts the dropdowns of a closed accordion late, and rebuilds one every time its
  // choices change (a LoRA/model refresh) -> the attributes have to be put back. Coalesced
  // to one pass per tick, and the :not([spellcheck]) filter keeps it to the new fields.
  // setTimeout and not requestAnimationFrame: rAF is paused while the tab is hidden, and
  // the fields would then stay unprotected until it came back to the foreground.
  let ncPending = false;
  new MutationObserver((muts) => {
    if (ncPending) return;
    for (const m of muts) {
      if (m.addedNodes.length) {
        ncPending = true;
        setTimeout(() => { ncPending = false; noCorrect(); }, 0);
        return;
      }
    }
  }).observe(document.body, {childList: true, subtree: true});

  // --- Click-to-zoom lightbox on the render ---
  // The gallery's native preview/fullscreen never zooms: a 2000x2000 render is always
  // shown scaled-to-fit, with a zoom-in cursor (our CSS) that promised a zoom. The
  // lightbox binds to the PREVIEW image only -- a thumbnail keeps its native click
  // (select into preview), so nothing doubles up.
  let lb = null, lbImg = null;
  const closeLb = () => { if (lb) { lb.style.display = 'none'; lbImg.src = ''; } };
  const ensureLb = () => {
    if (lb) return lb;
    lb = document.createElement('div');
    lb.className = 'cz-lightbox';
    lb.style.display = 'none';
    lb.innerHTML = '<span class="cz-close">&times;</span><img>';
    document.body.appendChild(lb);
    lbImg = lb.querySelector('img');
    lb.addEventListener('click', closeLb);            // backdrop or the X
    lbImg.addEventListener('click', (e) => {
      e.stopPropagation();
      // Toggle fit <-> 1:1. Once at 1:1 the box scrolls; keep the clicked point in view.
      const r = lbImg.getBoundingClientRect();
      const fx = (e.clientX - r.left) / Math.max(1, r.width);
      const fy = (e.clientY - r.top) / Math.max(1, r.height);
      if (lb.classList.toggle('cz-zoom')) {
        lb.scrollLeft = fx * lbImg.clientWidth - lb.clientWidth / 2;
        lb.scrollTop = fy * lbImg.clientHeight - lb.clientHeight / 2;
      }
    });
    return lb;
  };
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && lb && lb.style.display !== 'none') closeLb();
  });
  document.addEventListener('click', (e) => {
    const img = e.target.closest && e.target.closest('#cz_result img, #cz_gallery img');
    if (!img || e.target.closest('.thumbnail-item')) return;
    // The native fullscreen (the Fullscreen API) would sit ON TOP of the lightbox:
    // leave it first, then zoom.
    if (document.fullscreenElement) { try { document.exitFullscreen(); } catch (err) {} }
    e.preventDefault(); e.stopPropagation();
    const l = ensureLb();
    l.classList.remove('cz-zoom');
    lbImg.src = img.src;
    l.style.display = 'flex';
  }, true);
}
"""


FOOOCUS_CSS = """
.gradio-container { max-width: 100% !important; width: 100% !important; padding: 0 1rem !important; }
.dark, :root {
  --body-background-fill: #0b1018;
  --background-fill-primary: #0b1018;
  --background-fill-secondary: #11182400;
  --block-background-fill: #1a2233;
  --block-border-color: #2a3346;
  --border-color-primary: #2a3346;
  --input-background-fill: #141b29;
}
/* Aspect-preserving rendering: the image fully visible (contain), centred, never
   larger than the area -> no scrolling, no cover. The gallery sizes itself to the
   image (78vh ceiling), so no empty band and no cropped image any more. */
#cz_result { min-height: 60vh !important; }
#cz_result .grid-wrap, #cz_result .grid-container { min-height: 58vh !important; max-height: 82vh !important; }
#cz_result .empty, #cz_result .image-container { min-height: 56vh !important; }
#cz_result img {
  object-fit: contain !important;
  max-width: 100% !important;
  max-height: 78vh !important;
  width: auto !important;
  height: auto !important;
  margin-left: auto !important;
  margin-right: auto !important;
  cursor: zoom-in;
}
#cz_result .thumbnail-item, #cz_result .thumbnail-item img, #cz_result button img {
  object-fit: contain !important; }
#cz_prompt textarea, #cz_neg textarea { font-size: 1.04rem; }
/* A long prompt grows up to the ceiling (max_lines +20%) then SCROLLS, with a
   scrollbar visible on the dark theme - before, the growth depended on the
   Gradio version and the text looked cut off with no indication. */
#cz_prompt textarea { max-height: 17em; overflow-y: auto !important;
  scrollbar-width: thin; scrollbar-color: #5d6884 transparent; }
#cz_neg textarea { max-height: 9em; overflow-y: auto !important;
  scrollbar-width: thin; scrollbar-color: #5d6884 transparent; }
#cz_prompt textarea::-webkit-scrollbar, #cz_neg textarea::-webkit-scrollbar {
  width: 10px; }
#cz_prompt textarea::-webkit-scrollbar-thumb, #cz_neg textarea::-webkit-scrollbar-thumb {
  background: #5d6884; border-radius: 5px; }
#cz_prompt textarea::-webkit-scrollbar-track, #cz_neg textarea::-webkit-scrollbar-track {
  background: transparent; }
#cz_generate, #cz_edit_generate { font-size: 1.12rem; font-weight: 600;
  background: linear-gradient(180deg,#5a6376,#3b4356) !important; color: #fff !important;
  border: 1px solid #5d6884 !important; box-shadow: none !important; }
#cz_generate { min-height: 96px !important; height: 100% !important; }
#cz_edit_generate { min-height: 48px !important; }
#cz_generate:hover, #cz_edit_generate:hover { background: linear-gradient(180deg,#69738a,#454e63) !important; }
/* Animated spinner during a render (the .generating class is set/removed in JS) */
@keyframes cz-spin { to { transform: rotate(360deg); } }
#cz_generate.generating, #cz_edit_generate.generating { opacity: .85; }
#cz_generate.generating::after, #cz_edit_generate.generating::after { content: ""; display: inline-block;
  width: 15px; height: 15px; margin-left: 10px; vertical-align: middle;
  border: 2px solid rgba(255,255,255,.35); border-top-color: #fff; border-radius: 50%;
  animation: cz-spin .7s linear infinite; }
/* Styles block: an internal scroller */
#cz_styles { max-height: 340px; overflow-y: auto; padding-right: 6px; }
/* LoRA weight sliders: Gradio puts overflow-x:auto on .block with a
   min-width: min(160px, 100%). In the (narrow) Advanced column the slider's
   content overflows and Windows shows a horizontal scrollbar under every
   "Weight N". A slider has nothing to scroll sideways -> it is removed.
   overflow-y stays intact. */
.cz-lora-weight { overflow-x: hidden !important; }
/* Style preview on hover */
.cz-style-preview { position: fixed; z-index: 10000; pointer-events: none;
  border: 1px solid #2a3346; border-radius: 8px; overflow: hidden;
  box-shadow: 0 6px 24px rgba(0,0,0,.6); background: #0b1018; }
.cz-style-preview img { display: block; width: 110px; height: auto; }
/* Advanced gallery: an optional NSFW blur */
#cz_gallery.cz-blur img { filter: blur(18px); transition: filter .15s; }
#cz_gallery.cz-blur img:hover { filter: none; }
/* Fullscreen lightbox. The image is centred with margin:auto (NOT align/justify
   center: a flex-centred child larger than the box clips its top-left corner out of
   reach of the scrollbars). Fit mode caps at 95vw/95vh; .cz-zoom = 1:1, scrollable. */
.cz-lightbox { position: fixed; inset: 0; background: rgba(0,0,0,.93); z-index: 10001;
  display: flex; overflow: auto; cursor: zoom-out; }
.cz-lightbox img { max-width: 95vw; max-height: 95vh; object-fit: contain;
  margin: auto; cursor: zoom-in; }
.cz-lightbox.cz-zoom img { max-width: none; max-height: none; cursor: zoom-out; }
.cz-lightbox .cz-close { position: fixed; top: 14px; right: 26px; color: #fff;
  font-size: 44px; line-height: 1; cursor: pointer; font-weight: 300; z-index: 1; }
"""


# The tag-autocomplete's standalone JS (injected through gr.Blocks(head=...) ONLY when
# the feature is enabled -> zero JS/fetch when off). The placeholders are replaced at
# build time: __SRC__ (the CSVs' URLs), __LOCAL__ (the local assets, e.g. __wildcards__),
# __MAX__. The index: a global sort by popularity once, deduplication between sources,
# buckets by 2-character prefix, an early exit at MAX results.
TAG_AC_JS = r"""
(() => {
  const SRC = __SRC__, LOCAL = __LOCAL__, MAXR = __MAX__;
  const SEL = '#cz_prompt textarea, #cz_neg textarea';
  let E = [], BUCKET = new Map(), READY = false;
  let box = null, mirror = null, items = [], sel = -1, curTA = null, tok = null;
  let nq = 0, tq = 0;

  function parseText(text) {
    const out = [];
    for (const raw of text.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line || line.startsWith('#')) continue;
      if (line.indexOf(',') < 0) { out.push({t: line, n: 0, a: []}); continue; }
      const m = line.match(/^([^,]+),([^,]*),?([^,"]*),?"?(.*?)"?\s*$/);
      if (!m || !m[1].trim()) continue;
      const a = (m[4] || '').split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
      out.push({t: m[1].trim(), n: parseInt(m[3], 10) || 0, a: a});
    }
    return out;
  }

  function buildIndex(lists) {
    const t0 = performance.now();
    const best = new Map();
    for (const w of LOCAL) best.set(w.toLowerCase(), {t: w, n: 1e12, a: []});
    for (const list of lists) for (const e of list) {
      const k = e.t.toLowerCase(), p = best.get(k);
      if (!p) best.set(k, e);
      else { if (e.n > p.n) p.n = e.n; if (e.a.length && !p.a.length) p.a = e.a; }
    }
    E = [...best.values()].sort((x, y) => y.n - x.n);
    BUCKET = new Map();
    E.forEach((e, i) => {
      const keys = new Set([e.t.toLowerCase().slice(0, 2)]);
      for (const al of e.a) keys.add(al.slice(0, 2));
      for (const k of keys) { let b = BUCKET.get(k); if (!b) BUCKET.set(k, b = []); b.push(i); }
    });
    READY = true;
    console.log('[tagac] ready in ' + (performance.now() - t0).toFixed(0) + ' ms - '
                + E.length + ' entries, ' + SRC.length + ' source file(s)');
  }

  function query(q) {
    const t0 = performance.now();
    q = q.toLowerCase();
    const out = [], b = BUCKET.get(q.slice(0, 2)) || [];
    for (const i of b) {
      const e = E[i];
      if (e.t.toLowerCase().startsWith(q)) out.push({e: e, via: null});
      else { const al = e.a.find(x => x.startsWith(q)); if (al) out.push({e: e, via: al}); }
      if (out.length >= MAXR) break;
    }
    tq += performance.now() - t0; nq += 1;
    if (nq % 50 === 0)
      console.debug('[tagac] avg query ' + (tq / nq).toFixed(3) + ' ms over ' + nq + ' keystrokes');
    return out;
  }

  function tokenAt(v, caret) {
    let s = caret;
    while (s > 0 && v[s - 1] !== ',' && v[s - 1] !== '\n') s -= 1;
    while (s < caret && (v[s] === ' ' || v[s] === '\t')) s += 1;
    return {start: s, text: v.slice(s, caret)};
  }

  function ensureUI() {
    if (box) return;
    const st = document.createElement('style');
    st.textContent = '.czac{position:fixed;z-index:10001;background:#141b2e;border:1px solid #3c4864;'
      + 'border-radius:8px;font-size:13px;color:#dfe6f2;box-shadow:0 8px 24px rgba(0,0,0,.5);'
      + 'max-width:420px;overflow:hidden}'
      + '.czac div{padding:5px 10px;cursor:pointer;display:flex;gap:10px;justify-content:space-between}'
      + '.czac div.on{background:#2b3a5c}';
    document.head.appendChild(st);
    box = document.createElement('div');
    box.className = 'czac';
    box.style.display = 'none';
    document.body.appendChild(box);
    mirror = document.createElement('div');
    mirror.style.cssText = 'position:absolute;visibility:hidden;left:-9999px;top:0;'
      + 'white-space:pre-wrap;word-wrap:break-word;overflow:hidden;';
    document.body.appendChild(mirror);
  }

  function caretXY(ta) {
    ensureUI();
    const cs = getComputedStyle(ta);
    const props = ['fontFamily', 'fontSize', 'fontWeight', 'lineHeight', 'letterSpacing',
                   'paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft',
                   'borderTopWidth', 'borderLeftWidth', 'boxSizing'];
    for (const p of props) mirror.style[p] = cs[p];
    mirror.style.width = ta.clientWidth + 'px';
    mirror.textContent = ta.value.slice(0, ta.selectionStart);
    const mk = document.createElement('span');
    mk.textContent = '​';
    mirror.appendChild(mk);
    const r = ta.getBoundingClientRect();
    let lh = parseFloat(cs.lineHeight);
    if (!lh || isNaN(lh)) lh = parseFloat(cs.fontSize) * 1.3;
    return {x: Math.min(r.left + mk.offsetLeft - ta.scrollLeft, window.innerWidth - 430),
            y: r.top + mk.offsetTop - ta.scrollTop + lh};
  }

  function fmt(n) {
    if (n >= 1e12) return '';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (n >= 1e3) return (n / 1e3).toFixed(0) + 'k';
    return n > 0 ? String(n) : '';
  }

  function render(res, xy) {
    ensureUI();
    box.textContent = '';
    items = res; sel = 0;
    res.forEach((r, i) => {
      const d = document.createElement('div');
      const l = document.createElement('span');
      l.textContent = r.via ? r.e.t + '  (' + r.via + ')' : r.e.t;
      const c = document.createElement('span');
      c.textContent = fmt(r.e.n);
      c.style.opacity = '.55';
      d.appendChild(l); d.appendChild(c);
      if (i === 0) d.classList.add('on');
      d.addEventListener('mousedown', ev => { ev.preventDefault(); sel = i; pick(); });
      box.appendChild(d);
    });
    box.style.left = xy.x + 'px';
    box.style.top = xy.y + 'px';
    box.style.display = 'block';
  }

  function move(d) {
    if (!items.length) return;
    sel = (sel + d + items.length) % items.length;
    Array.prototype.forEach.call(box.children, (c, i) => c.classList.toggle('on', i === sel));
  }

  function close() { if (box) box.style.display = 'none'; items = []; sel = -1; }

  function pick() {
    if (sel < 0 || !items[sel] || !curTA) return;
    const e = items[sel].e, ta = curTA, v = ta.value, caret = ta.selectionStart;
    const text = e.t.indexOf('__') === 0 ? e.t : e.t.replace(/_/g, ' ');
    const before = v.slice(0, tok.start), after = v.slice(caret);
    const sep = after.trim() === '' ? ', ' : (/^\s*,/.test(after) ? '' : ', ');
    ta.value = before + text + sep + after;
    const pos = (before + text + sep).length;
    ta.setSelectionRange(pos, pos);
    ta.dispatchEvent(new Event('input', {bubbles: true}));
    close();
  }

  function onInput(ta) {
    if (!READY) return;
    curTA = ta;
    tok = tokenAt(ta.value, ta.selectionStart);
    if (tok.text.trim().length < 2) { close(); return; }
    const res = query(tok.text.trim());
    if (!res.length) { close(); return; }
    render(res, caretXY(ta));
  }

  document.addEventListener('input', ev => {
    const ta = ev.target;
    if (ta && ta.matches && ta.matches(SEL)) onInput(ta);
  }, true);
  document.addEventListener('keydown', ev => {
    if (!box || box.style.display === 'none') return;
    const ta = ev.target;
    if (!ta || !ta.matches || !ta.matches(SEL)) return;
    if (ev.key === 'ArrowDown') move(1);
    else if (ev.key === 'ArrowUp') move(-1);
    else if (ev.key === 'Tab' || ev.key === 'Enter') pick();
    else if (ev.key === 'Escape') close();
    else return;
    ev.preventDefault(); ev.stopPropagation();
  }, true);
  document.addEventListener('click', ev => { if (box && !box.contains(ev.target)) close(); }, true);
  window.addEventListener('resize', close);

  Promise.all(SRC.map(u => fetch(u).then(r => r.ok ? r.text() : '').catch(() => '')))
    .then(txts => buildIndex(txts.map(parseText)))
    .catch(e => console.warn('[tagac] init failed:', e));
})();
"""


# The autosuggest of the X/Y/Z value fields: after 3 characters typed, it offers the
# checkpoints / LoRAs VALID at opening time (the lists are injected at build time)
# according to the axis chosen; on the Prompt / Prompt S/R axes, it offers the
# __wildcards__ when the current token starts with __. The CSV segments are respected
# (quotes protected).
XYZ_AC_JS = r"""
(() => {
  const ROWS = __ROWS__;      // [[axis dropdown id, values textbox id], ...]
  const SRC = __SOURCES__;    // {ckpt: [...], lora: [...], wc: ["__name__", ...]}
  const MIN = 3, MAXR = 8;
  const AXMAP = {"Checkpoint": "ckpt", "LoRA": "lora", "LoRA + weight": "lora_w",
                 "Prompt": "wc", "Prompt S/R": "wc"};
  let box = null, items = [], sel = -1, cur = null;

  function ensureBox() {
    if (box) return box;
    box = document.createElement('div');
    box.style.cssText = 'position:fixed;z-index:10000;background:#1f2937;color:#e5e7eb;' +
      'border:1px solid #4b5563;border-radius:6px;font-size:13px;max-height:220px;' +
      'overflow-y:auto;box-shadow:0 4px 14px rgba(0,0,0,.45);display:none;min-width:220px';
    document.body.appendChild(box);
    return box;
  }
  function hide() { if (box) box.style.display = 'none'; items = []; sel = -1; cur = null; }
  function fieldOf(id) { const r = document.getElementById(id); return r ? r.querySelector('textarea, input') : null; }
  function axisOf(id) { const r = document.getElementById(id); const i = r && r.querySelector('input'); return i ? (i.value || '') : ''; }

  function segStart(v, pos) {
    let start = 0, inq = false;
    for (let i = 0; i < pos; i++) {
      const c = v[i];
      if (c === '"') inq = !inq;
      else if (c === ',' && !inq) start = i + 1;
    }
    return start;
  }

  function render() {
    const b = ensureBox();
    b.innerHTML = '';
    items.forEach((n, i) => {
      const d = document.createElement('div');
      d.textContent = n;
      d.style.cssText = 'padding:4px 10px;cursor:pointer;white-space:nowrap;overflow:hidden;' +
        'text-overflow:ellipsis;max-width:520px' + (i === sel ? ';background:#374151' : '');
      d.addEventListener('mousedown', ev => { ev.preventDefault(); accept(i); });
      b.appendChild(d);
    });
    const r = cur.el.getBoundingClientRect();
    b.style.left = r.left + 'px';
    b.style.top = (r.bottom + 2) + 'px';
    b.style.display = 'block';
  }

  function accept(i) {
    if (!cur || i < 0 || i >= items.length) return hide();
    const el = cur.el, v = el.value, pos = el.selectionStart;
    let insert = items[i], from = cur.from;
    if (cur.mode === 'lora_w') insert += ':1';
    const next = v.slice(0, from) + insert + v.slice(pos);
    el.value = next;
    const np = from + insert.length;
    el.setSelectionRange(np, np);
    el.dispatchEvent(new Event('input', {bubbles: true}));   // sync Gradio's state
    hide();
  }

  function onInput(el, axisId) {
    const mode = AXMAP[axisOf(axisId)];
    if (!mode) return hide();
    const v = el.value, pos = el.selectionStart;
    const start = segStart(v, pos);
    const seg = v.slice(start, pos);
    let q, from;
    if (mode === 'wc') {
      const m = seg.match(/(__[A-Za-z0-9_\-]*)$/);
      if (!m || m[1].length < 2 + MIN) return hide();
      q = m[1].toLowerCase(); from = pos - m[1].length;
    } else {
      const lead = seg.length - seg.replace(/^\s+/, '').length;
      q = seg.trim().toLowerCase(); from = start + lead;
      if (q.length < MIN) return hide();
    }
    const list = SRC[mode === 'lora_w' ? 'lora' : mode] || [];
    const starts = [], contains = [];
    for (const n of list) {
      const nl = n.toLowerCase();
      if (nl.startsWith(q)) starts.push(n);
      else if (nl.includes(q)) contains.push(n);
    }
    items = starts.concat(contains).slice(0, MAXR);
    if (!items.length) return hide();
    sel = 0; cur = {el, from, mode};
    render();
  }

  function attach() {
    let ok = 0;
    for (const [axId, tbId] of ROWS) {
      const el = fieldOf(tbId);
      if (!el || el.dataset.czXyzAc) { if (el) ok++; continue; }
      el.dataset.czXyzAc = '1'; ok++;
      el.addEventListener('input', () => onInput(el, axId));
      el.addEventListener('blur', () => setTimeout(hide, 150));
      el.addEventListener('keydown', ev => {
        if (!box || box.style.display === 'none') return;
        if (ev.key === 'ArrowDown') sel = Math.min(sel + 1, items.length - 1);
        else if (ev.key === 'ArrowUp') sel = Math.max(sel - 1, 0);
        else if (ev.key === 'Tab' || ev.key === 'Enter') { accept(sel); ev.preventDefault(); ev.stopPropagation(); return; }
        else if (ev.key === 'Escape') { hide(); ev.preventDefault(); return; }
        else return;
        ev.preventDefault(); render();
      }, true);
    }
    return ok === ROWS.length;
  }
  const t = setInterval(() => { if (attach()) clearInterval(t); }, 800);
  window.addEventListener('resize', hide);
  document.addEventListener('scroll', hide, true);
})();
"""
