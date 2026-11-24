const $=s=>document.querySelector(s),fmt=s=>{s=Math.round(s);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')};
const api=(p,o={})=>fetch('/api'+p,{...o,headers:{'X-Theia':'1',...(o.headers||{})}}).then(r=>r.status==401?(location='/login'):r.ok?r.json():r.text().then(t=>{try{t=JSON.parse(t).detail||t}catch(e){}throw t}));
const put=(p,b)=>api(p,{method:'PUT',body:JSON.stringify(b)}),postj=(p,b)=>api(p,{method:'POST',body:JSON.stringify(b)});
const fail=e=>alert(typeof e=='string'?e:e.message);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// share dialog: shareDlg({kind:'match',match:id}) -> expiry, views, passcode -> link shown once
function shareDlg(target,what){let d=$('#shdlg');if(!d){d=document.createElement('div');d.id='shdlg';d.className='panel';
 d.style.cssText='position:fixed;left:50%;top:80px;transform:translateX(-50%);z-index:9;width:min(420px,calc(100% - 32px));box-shadow:0 6px 24px #000a';document.body.appendChild(d)}
 d.hidden=false;d.innerHTML=`<h2>Share ${esc(what||target.kind)}</h2><div class="in">
  <div class="row">Link works for <select id="sh_d"><option value="1">1 day</option><option value="7" selected>7 days</option><option value="30">30 days</option><option value="90">90 days</option></select></div>
  <div class="row"><input id="sh_v" type="number" min="1" placeholder="Max views (optional)" style="width:11em"><input id="sh_p" placeholder="Passcode (optional)"></div>
  <div class="row"><button class="go" id="sh_go">Create link</button><button onclick="$('#shdlg').hidden=true">Close</button></div><div id="sh_out"></div>
  <p class="mut" style="margin:6px 0 0">Anyone with the link can watch until it expires. You can withdraw it under Shares.</p></div>`;
 $('#sh_go').onclick=async()=>{try{const r=await postj('/shares',{...target,days:+$('#sh_d').value,max_views:+$('#sh_v').value||null,passcode:$('#sh_p').value||null});
  $('#sh_out').innerHTML=`<div class="row"><input id="sh_u" readonly value="${esc(r.url)}" style="flex:1" onclick="this.select()"><button id="sh_c">Copy</button></div>`;
  $('#sh_c').onclick=()=>{navigator.clipboard?.writeText(r.url);$('#sh_u').select()};
  if(navigator.share)$('#sh_out').insertAdjacentHTML('beforeend','<div class="row"><button onclick="navigator.share({url:$(\'#sh_u\').value})">Send to...</button></div>')}catch(e){fail(e)}}}
