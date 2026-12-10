const createInspector = (()=>{
// Synchronized logical-pixel inspection. Does not modify inference or export buffers.
const byId=id=>document.getElementById(id);
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));

// CSS object-fit: contain, centered, including letterbox margins.
function fittedRect(rect,width,height){
 const scale=Math.min(rect.width/width,rect.height/height);
 const w=width*scale,h=height*scale;
 return {left:rect.left+(rect.width-w)/2,top:rect.top+(rect.height-h)/2,width:w,height:h,scale};
}

function logicalPoint(fit,x,y,cell,width,height){
 if(!(fit.scale>0)||x<fit.left||y<fit.top||x>=fit.left+fit.width||y>=fit.top+fit.height)return null;
 return {x:clamp(Math.floor((x-fit.left)/fit.scale/cell),0,Math.ceil(width/cell)-1),
         y:clamp(Math.floor((y-fit.top)/fit.scale/cell),0,Math.ceil(height/cell)-1)};
}

// Clip to real source pixels but retain the same cell-centered transform at image edges.
function cropRect(width,height,cell,x,y,side,zoom){
 const radius=(side-1)/2, ox=(x-radius)*cell, oy=(y-radius)*cell, span=side*cell;
 const sx=Math.max(0,ox),sy=Math.max(0,oy);
 const ex=Math.min(width,ox+span),ey=Math.min(height,oy+span);
 if(ex<=sx||ey<=sy)return null;
 const k=zoom/cell;
 return [sx,sy,ex-sx,ey-sy,(sx-ox)*k,(sy-oy)*k,(ex-sx)*k,(ey-sy)*k];
}

function createInspector(){
 const size=byId("inspect-size"),grid=byId("inspect-grid"),hint=byId("inspect-hint"),clear=byId("inspect-clear");
 const panels=["original","baseline","restored"].map(id=>{
  const canvas=byId(id),preview=canvas.parentElement;
  const marker=document.createElement("div");marker.className="inspect-marker";marker.hidden=true;marker.setAttribute("aria-hidden","true");
  const lens=document.createElement("div");lens.className="inspect-lens";lens.hidden=true;lens.setAttribute("aria-hidden","true");
  const zoomCanvas=document.createElement("canvas"),label=document.createElement("div");
  label.className="inspect-label";lens.append(zoomCanvas,label);preview.append(marker,lens);
  return {id,canvas,preview,marker,lens,zoomCanvas,label,ready:false};
 });
 let sourceReady=false,runCell=null,point=null,pinned=false,frame=0;
 const defaultHint="Hover any image to inspect matching cells. Click to pin.";
 function cellSize(){
  if(runCell!==null)return runCell;
  const n=Number(byId("cell").value);
  return Number.isInteger(n)&&n>=1&&n<=16?n:1;
 }
 function factor(panel){return panel.id==="original"?cellSize():1;}
 function imageRect(panel){return fittedRect(panel.canvas.getBoundingClientRect(),panel.canvas.width,panel.canvas.height);}
 function hide(){
  for(const p of panels){p.lens.hidden=true;p.marker.hidden=true;}
 }
 function updateHint(){
  clear.disabled=!pinned;
  if(!Number(size.value)){hint.textContent="Magnifier off.";return;}
  hint.textContent=point?("Cell "+point.x+", "+point.y+(pinned?" · Pinned · Click again or Esc to unpin":" · Click to pin")):defaultHint;
 }
 function dismiss(){point=null;pinned=false;hide();updateHint();}
 function queue(){
  if(frame)return;
  frame=requestAnimationFrame(()=>{frame=0;render();});
 }
 function render(){
  const zoom=Number(size.value),active=panels.filter(p=>p.ready);
  if(!zoom||!point||!sourceReady||!active.length){hide();updateHint();return;}
  const n=cellSize(),original=panels[0].canvas;
  if(point.x<0||point.y<0||point.x>=Math.ceil(original.width/n)||point.y>=Math.ceil(original.height/n)){dismiss();return;}
  const avail=Math.floor(Math.min(260,...active.map(p=>Math.min(p.preview.clientWidth-14,p.preview.clientHeight-34))));
  let side=Math.min(31,Math.floor(avail/zoom));
  if(side%2===0)side--;
  if(side<1){hide();updateHint();return;}
  const pixels=side*zoom,mid=(side-1)/2*zoom;
  for(const p of panels){
   if(!p.ready){p.lens.hidden=true;p.marker.hidden=true;continue;}
   const c=p.canvas,k=factor(p),fit=imageRect(p),box=p.preview.getBoundingClientRect();
   const sx=point.x*k,sy=point.y*k;
   if(sx>=c.width||sy>=c.height||!(fit.scale>0)){p.lens.hidden=true;p.marker.hidden=true;continue;}
   const pw=Math.min(k,c.width-sx)*fit.scale,ph=Math.min(k,c.height-sy)*fit.scale;
   const px=fit.left-box.left+sx*fit.scale,py=fit.top-box.top+sy*fit.scale;
   Object.assign(p.marker.style,{left:px+"px",top:py+"px",width:pw+"px",height:ph+"px"});
   p.marker.hidden=false;
   const z=p.zoomCanvas;
   if(z.width!==pixels||z.height!==pixels){z.width=pixels;z.height=pixels;}
   z.style.width=pixels+"px";z.style.height=pixels+"px";
   const ctx=z.getContext("2d");
   ctx.clearRect(0,0,pixels,pixels);ctx.imageSmoothingEnabled=false;
   const args=cropRect(c.width,c.height,k,point.x,point.y,side,zoom);
   if(args)ctx.drawImage(c,...args);
   if(grid.checked&&zoom>=6){
    ctx.strokeStyle="rgba(20,26,36,.4)";ctx.lineWidth=1;ctx.beginPath();
    for(let i=zoom;i<pixels;i+=zoom){ctx.moveTo(i+.5,0);ctx.lineTo(i+.5,pixels);ctx.moveTo(0,i+.5);ctx.lineTo(pixels,i+.5);}
    ctx.stroke();
   }
   ctx.lineWidth=1;ctx.strokeStyle="#101722";ctx.strokeRect(mid+.5,mid+.5,zoom-1,zoom-1);
   ctx.strokeStyle="#e4f5ff";ctx.strokeRect(mid+1.5,mid+1.5,zoom-3,zoom-3);
   p.label.textContent=(p.id==="original"?k+"×"+k+" source → ":"")+"cell "+point.x+", "+point.y+" · "+zoom+"px";
   p.lens.hidden=false;
   const lw=p.lens.offsetWidth,lh=p.lens.offsetHeight,cx=px+pw/2,cy=py+ph/2;
   const left=cx<p.preview.clientWidth/2?cx+14:cx-lw-14;
   const top=cy<p.preview.clientHeight/2?cy+14:cy-lh-14;
   p.lens.style.left=clamp(left,3,Math.max(3,p.preview.clientWidth-lw-3))+"px";
   p.lens.style.top=clamp(top,3,Math.max(3,p.preview.clientHeight-lh-3))+"px";
  }
  updateHint();
 }
 function pick(p,event){
  if(!sourceReady||!p.ready||!Number(size.value))return null;
  return logicalPoint(imageRect(p),event.clientX,event.clientY,factor(p),p.canvas.width,p.canvas.height);
 }
 for(const p of panels){
  p.preview.addEventListener("pointermove",event=>{
   if(pinned||event.pointerType==="touch")return;
   point=pick(p,event);queue();
  });
  p.preview.addEventListener("pointerleave",()=>{if(!pinned){point=null;queue();}});
  p.preview.addEventListener("click",event=>{
   if(!Number(size.value))return;
   if(pinned){dismiss();return;}
   const next=pick(p,event);
   if(next){point=next;pinned=true;queue();}
  });
 }
 size.addEventListener("change",()=>{if(!Number(size.value))dismiss();else queue();});
 grid.addEventListener("change",queue);
 clear.addEventListener("click",dismiss);
 byId("cell").addEventListener("input",()=>{if(runCell===null)dismiss();});
 document.addEventListener("keydown",event=>{if(event.key==="Escape"&&pinned)dismiss();});
 if(typeof ResizeObserver!=="undefined"){
  const observer=new ResizeObserver(()=>{if(point)queue();});
  for(const p of panels)observer.observe(p.preview);
 }else window.addEventListener("resize",queue);
 return {
  reset(){sourceReady=false;runCell=null;for(const p of panels)p.ready=false;dismiss();},
  setSource(){sourceReady=true;panels[0].ready=true;queue();},
  beginRun(n){runCell=n;for(const p of panels.slice(1))p.ready=false;dismiss();},
  markOutput(id){const p=panels.find(p=>p.id===id);if(p){p.ready=true;queue();}}
 };
}

return createInspector;
})();

function exportGeometry(width,height,choice,processedCell){
 const scale=choice==="cell"?processedCell:Number(choice);
 if(!Number.isInteger(width)||width<1||!Number.isInteger(height)||height<1||!Number.isInteger(scale)||scale<1||scale>32)throw Error("Invalid PNG pixel size or image dimensions");
 const w=width*scale,h=height*scale;
 return {scale,width:w,height:h,safe:w<=16384&&h<=16384&&w*h<=16777216};
}

function renderPngCanvas(canvas,geometry,createCanvas){
 if(!geometry.safe)throw Error("PNG exceeds preview export limit. Choose a smaller pixel size.");
 if(geometry.scale===1)return canvas;
 const output=createCanvas();
 output.width=geometry.width;output.height=geometry.height;
 const ctx=output.getContext("2d");
 if(!ctx)throw Error("Could not allocate PNG canvas");
 ctx.imageSmoothingEnabled=false;
 ctx.drawImage(canvas,0,0,output.width,output.height);
 return output;
}

const clamp=(n,a,b)=>Math.min(b,Math.max(a,n));
const dist=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2;
const rgbKey=(r,g,b)=>r*65536+g*256+b;
const rgbFrom=k=>[(k>>16)&255,(k>>8)&255,k&255];
const luma=a=>.2126*a[0]+.7152*a[1]+.0722*a[2];
const ACCENT_DIST_SQ=48*48;

function nearest(rgb,pal){let best=0,score=Infinity;for(let i=0;i<pal.length;i++){let d=dist(rgb,pal[i]);if(d<score){score=d;best=i;}}return best;}

// Preserve rare high-contrast 1px accents (e.g., eyes, highlights) when fitting a bounded palette.
function rescueHighContrastAccents(centers,bins,limit){
 if(limit<8||centers.length<4||!bins.length)return centers;
 const maxAccents=Math.min(4,Math.floor(limit/6));
 const protectedIdx=new Set();
 for(let pass=0;pass<maxAccents;pass++){
  let farBin=null,farDist=-1;
  for(const q of bins){
   let dMin=Infinity;
   for(const c of centers){const d=dist(q.rgb,c);if(d<dMin)dMin=d;}
   if(dMin>farDist){farDist=dMin;farBin=q;}
  }
  if(!farBin||farDist<ACCENT_DIST_SQ)break;
  if(centers.length<limit){
   protectedIdx.add(centers.length);
   centers.push(farBin.rgb.slice());
   continue;
  }
  let bestA=-1,bestB=-1,minPair=Infinity;
  for(let i=0;i<centers.length;i++){
   if(protectedIdx.has(i))continue;
   for(let j=i+1;j<centers.length;j++){
    if(protectedIdx.has(j))continue;
    const d=dist(centers[i],centers[j]);
    if(d<minPair){minPair=d;bestA=i;bestB=j;}
   }
  }
  if(bestA<0||farDist<=4*minPair)break;
  centers[bestA]=[0,1,2].map(c=>(centers[bestA][c]+centers[bestB][c])/2);
  centers[bestB]=farBin.rgb.slice();
  protectedIdx.add(bestB);
 }
 return centers;
}

function paletteFor(original,rgbSource,limit,protectAccents=true){
 let keys=new Set();for(let i=0;i<original.data.length;i+=4){if(original.data[i+3])keys.add(rgbKey(original.data[i],original.data[i+1],original.data[i+2]));if(keys.size>limit)break;}
 if(keys.size<=limit)return [...keys].sort((a,b)=>a-b).map(rgbFrom);
 let exact=new Set(),bins=new Map();
 for(let i=0;i<rgbSource.data.length;i+=4){if(!rgbSource.data[i+3])continue;let rgb=[rgbSource.data[i],rgbSource.data[i+1],rgbSource.data[i+2]];exact.add(rgbKey(...rgb));let k=(rgb[0]>>3)*1024+(rgb[1]>>3)*32+(rgb[2]>>3),b=bins.get(k)||{sum:[0,0,0],n:0};b.n++;for(let c=0;c<3;c++)b.sum[c]+=rgb[c];bins.set(k,b);}
 if(exact.size<=limit)return [...exact].sort((a,b)=>a-b).map(rgbFrom).sort((a,b)=>luma(a)-luma(b));
 let p=[...bins.entries()].sort((a,b)=>a[0]-b[0]).map(([,b])=>({rgb:b.sum.map(v=>v/b.n),weight:b.n**.75,n:b.n})),centers=[];
 if(p.length<=limit)centers=p.map(q=>q.rgb.slice());
 else{
  let first=p.reduce((a,b)=>a.weight>=b.weight?a:b);centers=[first.rgb.slice()];
  let bestD=new Float64Array(p.length).fill(Infinity);
  for(let k=1;k<limit;k++){let last=centers.at(-1),j=0,v=-1;for(let i=0;i<p.length;i++){bestD[i]=Math.min(bestD[i],dist(p[i].rgb,last));let score=bestD[i]*p[i].weight;if(score>v){j=i;v=score;}}if(v<=0)break;centers.push(p[j].rgb.slice());}
  for(let iter=0;iter<20;iter++){let sums=centers.map(()=>[0,0,0,0]);for(let q of p){let j=nearest(q.rgb,centers),s=sums[j];for(let c=0;c<3;c++)s[c]+=q.rgb[c]*q.weight;s[3]+=q.weight;}let move=0;centers=centers.map((c,j)=>{let s=sums[j];if(!s[3])return c;let next=s.slice(0,3).map(v=>v/s[3]);move+=dist(c,next);return next;});if(move<.01)break;}
  if(protectAccents)centers=rescueHighContrastAccents(centers,p,limit);
 }
 return [...new Set(centers.map(c=>rgbKey(...c.map(v=>clamp(Math.round(v),0,255)))))].sort((a,b)=>a-b).map(rgbFrom).sort((a,b)=>luma(a)-luma(b));
}

function floatToByte(v){return Math.round(clamp(v,0,1)*255);}

function validateModelConfig(c){
 if(!c||typeof c!=="object")return false;
 if(c.pipeline==="two_pass_cascade"&&Array.isArray(c.passes)&&c.passes.length===2){
  return c.passes.every(p=>p&&typeof p.onnx_file==="string"&&Number.isInteger(p.input_size)&&Number.isInteger(p.target_size)&&p.target_size>=1&&p.input_size>=p.target_size&&p.input_size<=128&&p.model?.name);
 }
 return Number.isInteger(c.input_size)&&Number.isInteger(c.target_size)&&c.target_size>=1&&c.input_size>=c.target_size&&c.input_size<=128&&Boolean(c.model?.name);
}

function formatModelSummary(c){
 if(c.pipeline==="two_pass_cascade"&&Array.isArray(c.passes)&&c.passes.length===2){
  const [p1,p2]=c.passes;
  const ep1=p1.epochs_completed??"unknown";
  const ep2=p2.epochs_completed??"unknown";
  const title=c.display_name||c.cascade_id||"Two-pass cascade";
  return `${title} · Pass 1: ${p1.model.name} (${ep1} ep) → Pass 2: ${p2.model.name} (${ep2} ep) · context ${p1.input_size} → ${p1.target_size}`;
 }
 return "Model: "+c.model.name+" · context "+c.input_size+" · output "+c.target_size+" · epochs completed "+(c.epochs_completed??(Number.isInteger(c.epoch)?c.epoch+1:"unknown"));
}

if(typeof document!=="undefined"){
const $=id=>document.getElementById(id);
const noInspector={reset(){},setSource(){},beginRun(){},markOutput(){}};
let inspector=noInspector;
try { inspector=createInspector(); } catch (e) {
 console.error("Magnifier initialization failed",e);
 const hint=$("inspect-hint");if(hint)hint.textContent="Magnifier unavailable; restoration still works.";
}
let processedCell=null;
const outputReady=new Set();
function syncExport(){
 const el=$("export-info");if(!el||!$("export-size"))return;
 if(processedCell===null||!outputReady.size){el.textContent="Restore an image to see the PNG dimensions.";return;}
 const canvas=$(outputReady.values().next().value),g=exportGeometry(canvas.width,canvas.height,$("export-size").value,processedCell);
 el.textContent=g.width+" × "+g.height+" px · "+g.scale+" × "+g.scale+" px per logical cell"+(g.safe?"":" · too large, choose smaller size");
}
function resetExport(cell=null){processedCell=cell;outputReady.clear();syncExport();}
$("export-size")?.addEventListener("change",syncExport);

function compareVisible(before,after){
 if(before.width!==after.width||before.height!==after.height||before.data.length!==after.data.length)throw Error("Cannot compare different dimensions");
 let visible=0,changed=0,absSum=0,maxDelta=0;
 const mask=new Uint8ClampedArray(before.data.length);
 for(let i=0;i<before.data.length;i+=4){
  if(!before.data[i+3]&&!after.data[i+3])continue;
  visible++;
  let d=Math.max(Math.abs(before.data[i]-after.data[i]),Math.abs(before.data[i+1]-after.data[i+1]),Math.abs(before.data[i+2]-after.data[i+2]));
  absSum+=Math.abs(before.data[i]-after.data[i])+Math.abs(before.data[i+1]-after.data[i+1])+Math.abs(before.data[i+2]-after.data[i+2]);
  maxDelta=Math.max(maxDelta,d);
  if(d||before.data[i+3]!==after.data[i+3]){
   changed++;mask.set([255,71,165,255],i);
  }else{
   const gray=Math.round((before.data[i]*.2126+before.data[i+1]*.7152+before.data[i+2]*.0722)*.45);
   mask.set([gray,gray,gray,255],i);
  }
 }
 return {visible,changed,mae:visible?absSum/(visible*3):0,maxDelta,mask};
}

function resetComparison(){
 const p=$("diff-panel");if(p){p.hidden=true;p.open=false;}
}
function showComparison(baseline,neural,stats){
 const panel=$("diff-panel");if(!panel)return;
 const d=compareVisible(baseline,neural);
 const percentage=(n,den)=>den?(100*n/den).toFixed(2)+"%":"n/a";
 $("diff-summary").textContent="Baseline vs neural · "+d.changed.toLocaleString()+" / "+d.visible.toLocaleString()+" visible cells differ ("+percentage(d.changed,d.visible)+")";
 $("diff-float").textContent=stats.changedByOne.toLocaleString()+" / "+stats.visible.toLocaleString()+" · "+percentage(stats.changedByOne,stats.visible);
 $("diff-final").textContent=d.changed.toLocaleString()+" · "+percentage(d.changed,d.visible);
 $("diff-mae").textContent=stats.visible?(stats.absSum/(3*stats.visible)).toFixed(4)+" / 255":"n/a";
 $("diff-tiles").textContent=stats.tiles.toLocaleString()+" · "+(stats.milliseconds/1000).toFixed(2)+" s";
 $("diff-active-tiles").textContent=stats.activeTiles+" / "+stats.tiles;
 $("diff-note").textContent=!stats.tiles?"No neural calls: the input has no visible cells.":!d.changed&&stats.changed?"The neural network changed raw RGB values, but no final palette colors changed.":!stats.changed?"The network returned effectively identical RGB values (tolerance 0.001 / 255).":d.changed?"The final images are not identical. Use the map to locate the changed cells.":"The final images are identical.";
 const c=$("diff-map");c.width=baseline.width;c.height=baseline.height;
 c.getContext("2d").putImageData(new ImageData(d.mask,c.width,c.height),0,0);
 panel.hidden=false;
}

const status=s=>$("status").textContent=s;
const yieldUI=()=>new Promise(r=>setTimeout(r,0));
let source=null, config=null, provider=null, busy=false;
let worker=null, workerReady=null, nextReqId=1;
const pendingReqs=new Map();

function ensureWorker(){
 if(!worker){
  worker=new Worker("./pixelarter-worker.mjs",{type:"module"});
  worker.onmessage=(event)=>{
   const msg=event.data;
   if(msg.type==="status"){status(msg.text);return;}
   if(msg.type==="backend_log"){
    const report=$("backend-report"),out=$("backend-results");
    if(report&&out){report.hidden=false;report.open=true;out.textContent=msg.lines.join("\n");}
    return;
   }
   const entry=pendingReqs.get(msg.id);
   if(!entry)return;
   pendingReqs.delete(msg.id);
   if(msg.type==="error"){
    const err=new Error(msg.message||"Worker error");
    err.cancelled=Boolean(msg.cancelled);
    entry.reject(err);
   }else{
    entry.resolve(msg);
   }
  };
  worker.onerror=(err)=>{
   console.error("Worker error",err);
   for(const [,entry] of pendingReqs)entry.reject(new Error(err.message||"Worker crashed"));
   pendingReqs.clear();
   worker=null;workerReady=null;
  };
 }
 if(!workerReady){
  workerReady=callWorker({type:"init",config});
 }
 return workerReady;
}

function callWorker(payload,transfer=[]){
 const id=nextReqId++;
 return new Promise((resolve,reject)=>{
  pendingReqs.set(id,{resolve,reject});
  worker.postMessage({...payload,id},transfer);
 });
}

function draw(id,im){const c=$(id);c.width=im.width;c.height=im.height;c.getContext("2d").putImageData(im,0,0);inspector.markOutput(id);outputReady.add(id);syncExport();}
function sample(im,n,method){
 const w=Math.ceil(im.width/n),h=Math.ceil(im.height/n),data=new Uint8ClampedArray(w*h*4),means=new Uint8ClampedArray(w*h*4);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  let bw=Math.min(n,im.width-x*n),bh=Math.min(n,im.height-y*n),mass=0,sum=[0,0,0],map=new Map();
  for(let j=0;j<bh;j++)for(let i=0;i<bw;i++){
   let p=((y*n+j)*im.width+x*n+i)*4,a=im.data[p+3];if(!a)continue;
   let rgb=[im.data[p],im.data[p+1],im.data[p+2]],key=rgbKey(...rgb);
   mass+=a;for(let k=0;k<3;k++)sum[k]+=rgb[k]*a;
   if(method==="medoid"){let d=(2*i-bw+1)**2+(2*j-bh+1)**2,idx=j*bw+i,old=map.get(key);if(!old)map.set(key,{rgb,mass:a,d,idx});else{old.mass+=a;if(d<old.d||(d===old.d&&idx<old.idx)){old.d=d;old.idx=idx;}}}
  }
  let out=(y*w+x)*4;if(2*mass<255*bw*bh)continue;
  let mean=sum.map(s=>Math.floor(s/mass+.5)),chosen=mean;
  if(method==="medoid"){
   let points=[...map.values()],best=null,bestScore=Infinity;
   for(let p of points){let score=0;for(let q of points)score+=q.mass*Math.sqrt(dist(p.rgb,q.rgb));let tol=Math.max(1,score)*1e-14;if(score<bestScore-tol||Math.abs(score-bestScore)<=tol&&(!best||p.d<best.d||p.d===best.d&&p.idx<best.idx)){best=p;bestScore=score;}}
   chosen=best.rgb;
  }
  means.set([...mean,255],out);data.set([...chosen,255],out);
 }
 return {sampled:new ImageData(data,w,h),means:new ImageData(means,w,h)};
}
function project(rgb,mask,pal){let data=new Uint8ClampedArray(mask.data.length);for(let i=0;i<data.length;i+=4){if(!mask.data[i+3])continue;if(!pal.length)throw Error("No visible palette");let j=nearest([rgb.data[i],rgb.data[i+1],rgb.data[i+2]],pal);data.set([...pal[j],255],i);}return new ImageData(data,mask.width,mask.height);}

const toolbarIds=["run","image","cell","colors","method","palette-source","backend","backend-test"];
$("backend-test").onclick=async()=>{
 if(busy||!config)return;busy=true;const before=toolbarIds.map(id=>$(id).disabled);
 for(const id of toolbarIds)$(id).disabled=true;
 try{
  await ensureWorker();
  const res=await callWorker({type:"verify_backends",force:true,baseUrl:window.location.href});
  status("Backend test complete · Auto will use "+(res.selected==="webgpu"?"WebGPU":"WASM CPU"));
 }catch(e){console.error(e);status("Backend test failed: "+e.message);}
 finally{busy=false;toolbarIds.forEach((id,i)=>$(id).disabled=before[i]);}
};

$("cancel")?.addEventListener("click",()=>{
 if(worker&&busy){
  worker.postMessage({type:"cancel"});
  status("Cancelling restoration…");
 }
});

function save(id,name){
 try{
  if(!outputReady.has(id)||processedCell===null)return;
  const c=$(id),g=exportGeometry(c.width,c.height,$("export-size")?.value??"cell",processedCell);
  const png=renderPngCanvas(c,g,()=>document.createElement("canvas"));
  png.toBlob(blob=>{
   if(!blob){status("PNG export failed: browser could not encode the image.");return;}
   let u=URL.createObjectURL(blob),a=document.createElement("a");
   a.href=u;a.download=name+"-"+g.width+"x"+g.height+"-px"+g.scale+".png";
   a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);
  },"image/png");
 }catch(e){status("PNG export: "+e.message);}
}
$("savebase").onclick=()=>save("baseline","pixelarter-baseline");
$("savenn").onclick=()=>save("restored","pixelarter-restored");

$("image").onchange=async()=>{if(busy)return;source=null;inspector.reset();resetExport();resetComparison();$("run").disabled=true;$("savebase").disabled=true;$("savenn").disabled=true;let file=$("image").files[0];if(!file)return;status("Opening image…");let bmp;try{if(file.size>20*1024*1024)throw Error("File exceeds 20 MiB preview limit");try{bmp=await createImageBitmap(file,{colorSpaceConversion:"none",premultiplyAlpha:"none"});}catch{bmp=await createImageBitmap(file);}if(bmp.width*bmp.height>4000000)throw Error("Image exceeds 4 megapixels");let c=$("original");c.width=bmp.width;c.height=bmp.height;let ctx=c.getContext("2d",{willReadFrequently:true});ctx.drawImage(bmp,0,0);source=ctx.getImageData(0,0,c.width,c.height);inspector.setSource();$("sourceinfo").textContent=c.width+" × "+c.height+" px";for(let id of ["baseline","restored"]){$(id).width=1;$(id).height=1;}$("run").disabled=false;status("Choose the logical cell size and restore.");}catch(e){console.error("Image decode failed",e);status("Image load failed: "+(e.message||String(e)));}finally{bmp?.close();}};

$("run").onclick=async()=>{
 if(!source||busy)return;
 busy=true;
 for(let id of [...toolbarIds,"savebase","savenn"])$(id).disabled=true;
 const cancelBtn=$("cancel");if(cancelBtn)cancelBtn.hidden=false;
 try{
  let n=Number($("cell").value),limit=Number($("colors").value);
  if(!Number.isInteger(n)||n<1||n>16||!Number.isInteger(limit)||limit<2||limit>256)throw Error("Invalid cell size or palette limit");
  let w=Math.ceil(source.width/n),h=Math.ceil(source.height/n);
  if(w*h>131072)throw Error("Preview limit: 131,072 logical pixels. Increase cell size.");
  inspector.beginRun(n);resetExport(n);resetComparison();$("baseline").width=1;$("baseline").height=1;$("restored").width=1;$("restored").height=1;
  status("Sampling grid…");await yieldUI();
  let {sampled,means}=sample(source,n,$("method").value),visible=false,transparent=false;
  for(let i=3;i<means.data.length;i+=4){if(means.data[i])visible=true;else transparent=true;}
  const palSlots=limit-Number(transparent);
  const useNeuralPalette=Boolean(config)&&($("palette-source")?.value!=="input");
  if(!config){
   let pal=visible?paletteFor(source,means,palSlots,true):[];
   const baselineResult=project(sampled,means,pal);draw("baseline",baselineResult);$("savebase").disabled=false;
   status("Baseline ready · "+w+" × "+h+" · model not installed yet.");return;
  }
  let pal=null,baselineResult=null;
  if(!useNeuralPalette){
   status("Fitting input palette (1px accent protection)…");await yieldUI();
   pal=visible?paletteFor(source,means,palSlots,true):[];
   baselineResult=project(sampled,means,pal);draw("baseline",baselineResult);$("savebase").disabled=false;
  }
  status("Loading neural cascade…");await yieldUI();
  let rgb=sampled,stats={visible:0,changed:0,changedByOne:0,absSum:0,maxDelta:0,tiles:0,milliseconds:0,activeTiles:0};
  if(visible){
   await ensureWorker();
   const inputCopy=sampled.data.slice();
   const res=await callWorker(
    {type:"infer",width:sampled.width,height:sampled.height,rgbaBuffer:inputCopy.buffer,backendChoice:$("backend").value,baseUrl:window.location.href},
    [inputCopy.buffer]
   );
   rgb=new ImageData(new Uint8ClampedArray(res.rgbaBuffer),res.width,res.height);
   stats=res.stats;
   provider=res.provider;
  }
  if(useNeuralPalette){
   status("Fitting palette from neural output (1px accent protection)…");await yieldUI();
   pal=visible?paletteFor(source,rgb,palSlots,true):[];
   baselineResult=project(sampled,means,pal);draw("baseline",baselineResult);$("savebase").disabled=false;
  }
  const neuralResult=project(rgb,means,pal);draw("restored",neuralResult);$("savenn").disabled=false;
  const modelTag=config.cascade_id||config.model.name;
  $("engine").textContent=(provider||"No visible pixels")+" · "+modelTag;
  status("Done · "+w+" × "+h+" logical pixels · "+(pal.length+Number(transparent))+" palette slots");
  try{showComparison(baselineResult,neuralResult,stats);}catch(e){console.error("Comparison display failed",e);}
 }catch(e){
  if(e.cancelled){status("Restoration cancelled.");}
  else{console.error(e);status("Error: "+e.message);}
 }finally{
  busy=false;
  if(cancelBtn)cancelBtn.hidden=true;
  for(let id of toolbarIds)$(id).disabled=false;
 }
};

status("Select an image to begin.");
(async()=>{
 try{
  let r=await fetch("./config.json",{cache:"no-cache"});
  if(!r.ok)throw Error("No model configuration");
  let c=await r.json();
  if(!validateModelConfig(c))throw Error("Invalid model configuration");
  config=c;
  $("backend-test").disabled=false;
  $("modelstate").textContent=formatModelSummary(c);
 }catch(e){
  $("modelstate").textContent="Model not installed · classical baseline only.";
 }
})();
}
