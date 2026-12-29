const $=s=>document.querySelector(s),fmt=s=>{s=Math.round(s);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')};
const inflight=new Map,api=(p,o={})=>{if(!o.method||o.body instanceof Blob)return send(p,o);const k=o.method+p+(o.body||'');
 if(!inflight.has(k))inflight.set(k,send(p,o).finally(()=>inflight.delete(k)));return inflight.get(k)},send=(p,o)=>fetch('/api'+p,{...o,headers:{'X-Theia':'1',...(o.headers||{})}}).then(r=>r.status==401?(location='/login'):r.ok?r.json():r.text().then(t=>{try{t=JSON.parse(t).detail||t}catch(e){}throw t}));
const put=(p,b)=>api(p,{method:'PUT',body:JSON.stringify(b)}),postj=(p,b)=>api(p,{method:'POST',body:JSON.stringify(b)});
const fail=e=>alert(typeof e=='string'?e:e.message);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// share dialog: shareDlg({kind:'match',match:id}) -> expiry, views, passcode -> link shown once
function shareDlg(target,what){let d=$('#shdlg');if(!d){d=document.createElement('div');d.id='shdlg';d.className='panel dlg';d.setAttribute('role','dialog');
 document.body.appendChild(d)}
 d.hidden=false;d.innerHTML=`<h2>Share ${esc(what||target.kind)}</h2><div class="in">
  <div class="row"><label class="f">Link works for<select id="sh_d"><option value="1">1 day</option><option value="7" selected>7 days</option><option value="30">30 days</option><option value="90">90 days</option></select></label></div>
  <div class="row"><label class="f">Max views (optional)<input id="sh_v" type="number" min="1"></label><label class="f grow">Passcode (optional)<input id="sh_p"></label></div>
  <div class="row"><button class="go" id="sh_go">Create link</button><button onclick="$('#shdlg').hidden=true">Close</button></div><div id="sh_out"></div>
  <p class="mut" style="margin:6px 0 0">Anyone with the link can watch until it expires. You can withdraw it under Shares.</p></div>`;
 $('#sh_go').onclick=async()=>{try{const r=await postj('/shares',{...target,days:+$('#sh_d').value,max_views:+$('#sh_v').value||null,passcode:$('#sh_p').value||null});
  $('#sh_out').innerHTML=`<div class="row"><input aria-label="Share link" id="sh_u" readonly value="${esc(r.url)}" style="flex:1" onclick="this.select()"><button id="sh_c">Copy link</button></div>`;
  $('#sh_c').onclick=()=>{navigator.clipboard?.writeText(r.url);$('#sh_u').select()};
  if(navigator.share)$('#sh_out').insertAdjacentHTML('beforeend','<div class="row"><button onclick="navigator.share({url:$(\'#sh_u\').value})">Send to...</button></div>')}catch(e){fail(e)}}}
// headline numbers: stats([['Touches',12],...])
const stats=a=>`<dl class="stats">${a.map(([l,v])=>`<div><dt>${l}</dt><dd>${v}</dd></div>`).join('')}</dl>`;
const totals=t=>stats([['Touches',t.touches],['Serves',t.serves],['Aces',t.aces],['Attacks',t.attacks],['Kills',t.kills],['Receptions',t.receptions],['Errors',t.errors],['Unclear serves',t.unclear]]);
// 1: placeholders shaped like the rows that are coming
const skel=(n=4,what='Loading')=>`<div class="skel" role="status" aria-label="${what}">${'<i></i>'.repeat(n)}</div>`;
// 5: act at once, offer undo (only for reversible actions)
function toast(msg,undo){let t=$('#toast');if(!t){t=document.createElement('div');t.id='toast';t.setAttribute('role','status');document.body.appendChild(t)}
 t.innerHTML=`<span>${esc(msg)}</span>`;if(undo){const b=document.createElement('button');b.textContent='Undo';b.onclick=()=>{t.hidden=true;Promise.resolve(undo()).catch(fail)};t.appendChild(b)}
 t.hidden=false;clearTimeout(t._h);t._h=setTimeout(()=>t.hidden=true,6000)}
// 10, 11: on phones dialogs are bottom sheets; drag the heading down or flick to close, catchable at any point
document.addEventListener('pointerdown',e=>{const h=e.target.closest('.dlg>h2');if(!h||!matchMedia('(max-width:600px)').matches)return;
 const d=h.parentElement,y0=e.clientY,t0=e.timeStamp;let dy=0;d.style.transition='none';h.setPointerCapture(e.pointerId);
 h.onpointermove=m=>{dy=Math.max(0,m.clientY-y0);d.style.transform=`translateY(${dy}px)`};
 h.onpointerup=h.onpointercancel=u=>{h.onpointermove=h.onpointerup=h.onpointercancel=null;d.style.transition=d.style.transform='';
  if(dy>100||dy>30&&dy/(u.timeStamp-t0)>.5)d.hidden=true}});
