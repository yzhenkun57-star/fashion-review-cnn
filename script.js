const $=id=>document.getElementById(id), fmt=x=>(x*100).toFixed(2)+'%';
const file=$('file'), preview=$('preview'), img=preview.querySelector('img');
let selected=null, url='', ready=false, busy=false, seq=0;

function message(s,err=false){
  $('empty').hidden=false; $('output').hidden=true;
  $('empty').textContent=s; $('empty').classList.toggle('error',err);
  $('speed').textContent=err?'未完成':'等待识别';
}
function controls(){
  $('submit').disabled=!selected||!ready||busy;
  $('pick').disabled=busy; preview.disabled=busy;
  for(const b of $('examples').children)b.disabled=busy;
}
async function choose(f,button=null){
  if(!f||busy)return;
  const current=++seq;
  selected=null; controls(); $('fileMeta').textContent='JPG / PNG / WebP　≤ 5 MB';
  img.hidden=true; $('drop').hidden=false; preview.classList.remove('active');
  for(const b of $('examples').children)b.classList.toggle('chosen',b===button);
  if(url)URL.revokeObjectURL(url);
  if(!/\.(jpe?g|png|webp)$/i.test(f.name)||!['image/jpeg','image/png','image/webp'].includes(f.type))
    return message('文件格式不支持，请选择 JPG、PNG 或 WebP。',true);
  if(!f.size||f.size>5242880)return message('文件不能为空，大小不得超过 5 MB。',true);
  img.src=url=URL.createObjectURL(f);
  try{await img.decode()}catch{if(current===seq)message('图片损坏或无法读取，请重新选择。',true);return}
  if(current!==seq)return;
  if(img.naturalWidth*img.naturalHeight>12000000)return message('图片超过 1200 万像素。',true);
  selected=f;img.hidden=false;$('drop').hidden=true;preview.classList.add('active');
  $('fileMeta').textContent=(f.name.length>23?f.name.slice(0,18)+'…':f.name)+'　'+(f.size/1024).toFixed(1)+' KB';
  $('pick').textContent='重新选择'; $('submit').textContent='开始识别　→';
  message('图片已就绪，点击「开始识别」获取结果。'); controls();
}
$('pick').onclick=preview.onclick=()=>file.click();
file.onchange=()=>{choose(file.files[0]);file.value=''};
preview.ondragover=e=>e.preventDefault();
preview.ondrop=e=>{e.preventDefault();choose(e.dataTransfer.files[0])};
async function init(){
  try{
    const r=await fetch('/model-info'); if(!r.ok)throw Error();
    const cfg=await r.json();ready=true;
    $('status').textContent='模型已就绪';
    $('model').textContent='PyTorch　/　'+cfg.run+'　/　CPU　/　28 × 28 灰度　/　复核阈值 '+fmt(cfg.threshold);
    controls();
  }catch{$('status').textContent='服务不可用';message('请检查后端连接后刷新页面。',true)}
}
for(const id of [12954,51046,42049,6263,24360,30463,26814,16754,15927,24083]){
  const btn=document.createElement('button'), photo=new Image();
  photo.src='/demo/'+id;photo.alt='试用留出样本 '+id;
  btn.append(photo);$('examples').append(btn);btn.title='样本 '+id;
  btn.onclick=async()=>{
    try{const r=await fetch(photo.src);if(!r.ok)throw Error();
      await choose(new File([await r.blob()],'demo_'+String(id).padStart(5,'0')+'.png',{type:'image/png'}),btn)
    }catch{message('样本读取失败，请检查服务或改用本地图片。',true)}
  };
}
$('submit').onclick=async()=>{
  if(!selected||busy)return;
  busy=true;controls();message('模型正在识别…');$('speed').textContent='推理中';
  const body=new FormData();body.append('file',selected);
  try{
    const r=await fetch('/predict',{method:'POST',body,signal:AbortSignal.timeout(20000)});
    const d=await r.json();if(!r.ok)throw Error(d.error);
    $('label').textContent=d.prediction;$('conf').textContent=fmt(d.confidence);
    $('speed').textContent='处理与推理 '+d.latency_ms.toFixed(2)+' ms';$('bars').replaceChildren();
    d.top3.forEach(item=>{
      const row=document.createElement('div');
      row.innerHTML='<span></span><i><em></em></i><span></span>';
      row.firstChild.textContent=item.label;row.lastChild.textContent=fmt(item.score);
      row.querySelector('em').style.width=fmt(item.score);$('bars').append(row);
    });
    const a=$('advice');a.classList.toggle('warn',d.review);
    a.querySelector('strong').textContent=d.review?'建议人工复核':'可自动归类';
    a.querySelector('p').textContent=d.review?'得分低于 '+fmt(d.threshold)+'，请对照原图检查前两类的差别。':'得分达到 '+fmt(d.threshold)+'。若图中有多个物品，请另行确认。';
    $('empty').hidden=true;$('output').hidden=false;$('submit').textContent='再次预测　→';
  }catch(e){message(e.name==='Error'&&e.message?e.message:'请求失败，请确认服务可用后重试。',true)}
  finally{busy=false;controls()}
};
init();
