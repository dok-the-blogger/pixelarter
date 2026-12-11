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
const NUM_FINE_BUCKETS=262144;
const NUM_COARSE_BUCKETS=32768;
const ORT_URL="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_PATHS="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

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

// Carry private HF Space temporary frame authorization (__sign) strictly on same-origin requests.
function resolveSignedSpaceUrl(relPath,pageHref){
 if(!pageHref)return null;
 const page=new URL(pageHref);
 const target=new URL(relPath,page);
 if(target.origin!==page.origin)return null;
 const sign=page.searchParams.get("__sign");
 if(!sign||target.searchParams.has("__sign"))return null;
 target.searchParams.set("__sign",sign);
 return target.toString();
}

async function fetchSpaceAsset(relPath,init={cache:"no-cache"},fetchImpl=globalThis.fetch,pageHref=globalThis.location?.href){
 let res=await fetchImpl(relPath,init);
 if((res.status===401||res.status===403)&&pageHref){
  const signed=resolveSignedSpaceUrl(relPath,pageHref);
  if(signed)res=await fetchImpl(signed,init);
 }
 return res;
}

// --- Self-contained deterministic 6-bit + OKLab FPS palette extractor (shared by Blob Worker & fallback) ---
function roundHalfToEven(v){
 const f=Math.floor(v);
 const d=v-f;
 if(d>0.5)return f+1;
 if(d<0.5)return f;
 return (f&1)===0?f:f+1;
}

function srgbToLinearScalar(c){
 const clamped=c<=0?0:c>=1?1:c;
 if(clamped<=0.04045)return clamped/12.92;
 const base=(clamped+0.055)/1.055;
 return Math.pow(base>1e-8?base:1e-8,2.4);
}

function rgbToOklabTriple(r,g,b,out,offset){
 const lr=srgbToLinearScalar(r);
 const lg=srgbToLinearScalar(g);
 const lb=srgbToLinearScalar(b);
 const lIn=0.4122214708*lr+0.5363325363*lg+0.0514459929*lb;
 const mIn=0.2119034982*lr+0.6806995451*lg+0.1073969566*lb;
 const sIn=0.0883024619*lr+0.2817188376*lg+0.6299787005*lb;
 const lCh=Math.pow(lIn>1e-8?lIn:1e-8,1.0/3.0);
 const mCh=Math.pow(mIn>1e-8?mIn:1e-8,1.0/3.0);
 const sCh=Math.pow(sIn>1e-8?sIn:1e-8,1.0/3.0);
 out[offset]=0.2104542553*lCh+0.7936177850*mCh-0.0040720468*sCh;
 out[offset+1]=1.9779984951*lCh-2.4285922050*mCh+0.4505937099*sCh;
 out[offset+2]=0.0259040371*lCh+0.7827717662*mCh-0.8086757660*sCh;
}

function createPaletteExtractor(maxPixels=64*64){
 const weightAcc=new Float64Array(NUM_FINE_BUCKETS);
 const sumR=new Float64Array(NUM_FINE_BUCKETS);
 const sumG=new Float64Array(NUM_FINE_BUCKETS);
 const sumB=new Float64Array(NUM_FINE_BUCKETS);
 let capPixels=Math.max(1,maxPixels);
 let usedBuckets=new Int32Array(capPixels);
 let pixelsR=new Float32Array(capPixels);
 let pixelsG=new Float32Array(capPixels);
 let pixelsB=new Float32Array(capPixels);
 let pixelsLab=new Float32Array(capPixels*3);
 let minDist=new Float32Array(capPixels);

 function ensureCapacity(nPixels){
  if(nPixels<=capPixels)return;
  capPixels=nPixels;
  usedBuckets=new Int32Array(capPixels);
  pixelsR=new Float32Array(capPixels);
  pixelsG=new Float32Array(capPixels);
  pixelsB=new Float32Array(capPixels);
  pixelsLab=new Float32Array(capPixels*3);
  minDist=new Float32Array(capPixels);
 }

 function extract(patchCHW,h=64,w=64,paletteSize=48,fineBuckets=true){
  if(!Number.isInteger(paletteSize)||paletteSize<2)throw new Error(`paletteSize must be an integer >= 2, got ${paletteSize}`);
  const nPixels=h*w;
  if(patchCHW.length<3*nPixels)throw new Error(`Expected CHW buffer of at least ${3*nPixels} floats, got ${patchCHW.length}`);
  ensureCapacity(nPixels);
  const gOff=nPixels,bOff=2*nPixels;
  for(let idx=0;idx<nPixels;idx++){
   let r=patchCHW[idx],g=patchCHW[gOff+idx],b=patchCHW[bOff+idx];
   r=r<=0?0:r>=1?1:r;
   g=g<=0?0:g>=1?1:g;
   b=b<=0?0:b>=1?1:b;
   pixelsR[idx]=r;pixelsG[idx]=g;pixelsB[idx]=b;
   rgbToOklabTriple(r,g,b,pixelsLab,idx*3);
  }
  const quantMax=fineBuckets?63.0:31.0;
  const shiftR=fineBuckets?12:10;
  const shiftG=fineBuckets?6:5;
  const maxBucket=fineBuckets?NUM_FINE_BUCKETS-1:NUM_COARSE_BUCKETS-1;
  let usedCount=0;
  for(let y=0;y<h;y++){
   const yu=y>0?y-1:0,yd=y+1<h?y+1:h-1;
   const row=y*w,rowU=yu*w,rowD=yd*w;
   for(let x=0;x<w;x++){
    const idx=row+x;
    const r=pixelsR[idx],g=pixelsG[idx],b=pixelsB[idx];
    const iu=rowU+x,id=rowD+x,il=row+(x>0?x-1:0),ir=row+(x+1<w?x+1:w-1);
    const du=Math.max(Math.abs(r-pixelsR[iu]),Math.abs(g-pixelsG[iu]),Math.abs(b-pixelsB[iu]));
    const dd=Math.max(Math.abs(r-pixelsR[id]),Math.abs(g-pixelsG[id]),Math.abs(b-pixelsB[id]));
    const dl=Math.max(Math.abs(r-pixelsR[il]),Math.abs(g-pixelsG[il]),Math.abs(b-pixelsB[il]));
    const dr=Math.max(Math.abs(r-pixelsR[ir]),Math.abs(g-pixelsG[ir]),Math.abs(b-pixelsB[ir]));
    const maxNbr=Math.max(Math.max(du,dd),Math.max(dl,dr));
    const flatW=Math.fround(Math.exp(-12.0*maxNbr));
    const pixelW=fineBuckets?Math.fround(flatW*flatW+1e-4):Math.fround(flatW+1e-4);
    let qr=roundHalfToEven(Math.fround(r*quantMax));
    let qg=roundHalfToEven(Math.fround(g*quantMax));
    let qb=roundHalfToEven(Math.fround(b*quantMax));
    qr=qr<0?0:qr>quantMax?quantMax:qr;
    qg=qg<0?0:qg>quantMax?quantMax:qg;
    qb=qb<0?0:qb>quantMax?quantMax:qb;
    const bucket=(qr<<shiftR)|(qg<<shiftG)|qb;
    if(bucket<=maxBucket){
     if(weightAcc[bucket]===0)usedBuckets[usedCount++]=bucket;
     weightAcc[bucket]+=pixelW;
     sumR[bucket]+=pixelW*r;
     sumG[bucket]+=pixelW*g;
     sumB[bucket]+=pixelW*b;
    }
   }
  }
  const kFlat=Math.floor(paletteSize/2);
  const kFps=paletteSize-kFlat;
  const topBuckets=new Int32Array(kFlat);
  const topWeights=new Float64Array(kFlat);
  const topCount=Math.min(kFlat,usedCount);
  let filled=0;
  for(let u=0;u<usedCount;u++){
   const b=usedBuckets[u],wVal=weightAcc[b];
   if(filled<kFlat){
    let pos=filled;
    while(pos>0&&(wVal>topWeights[pos-1]||(wVal===topWeights[pos-1]&&b<topBuckets[pos-1]))){
     topWeights[pos]=topWeights[pos-1];topBuckets[pos]=topBuckets[pos-1];pos--;
    }
    topWeights[pos]=wVal;topBuckets[pos]=b;filled++;
   }else{
    const lastW=topWeights[kFlat-1],lastB=topBuckets[kFlat-1];
    if(wVal>lastW||(wVal===lastW&&b<lastB)){
     let pos=kFlat-1;
     while(pos>0&&(wVal>topWeights[pos-1]||(wVal===topWeights[pos-1]&&b<topBuckets[pos-1]))){
      topWeights[pos]=topWeights[pos-1];topBuckets[pos]=topBuckets[pos-1];pos--;
     }
     topWeights[pos]=wVal;topBuckets[pos]=b;
    }
   }
  }
  const out=new Float32Array(paletteSize*3);
  const anchorsLab=new Float32Array(kFlat*3);
  let fallbackR=0,fallbackG=0,fallbackB=0;
  if(topCount>0){
   const b0=topBuckets[0];
   const d0=weightAcc[b0]>1e-8?weightAcc[b0]:1e-8;
   fallbackR=sumR[b0]/d0;fallbackG=sumG[b0]/d0;fallbackB=sumB[b0]/d0;
  }
  for(let k=0;k<kFlat;k++){
   let ar,ag,ab;
   if(k<topCount&&topWeights[k]>0){
    const b=topBuckets[k];
    const denom=weightAcc[b]>1e-8?weightAcc[b]:1e-8;
    ar=sumR[b]/denom;ag=sumG[b]/denom;ab=sumB[b]/denom;
   }else{
    ar=fallbackR;ag=fallbackG;ab=fallbackB;
   }
   const off=k*3;
   out[off]=ar<=0?0:ar>=1?1:ar;
   out[off+1]=ag<=0?0:ag>=1?1:ag;
   out[off+2]=ab<=0?0:ab>=1?1:ab;
   rgbToOklabTriple(ar,ag,ab,anchorsLab,off);
  }
  for(let u=0;u<usedCount;u++){
   const b=usedBuckets[u];
   weightAcc[b]=0;sumR[b]=0;sumG[b]=0;sumB[b]=0;
  }
  const uniqueFlat=Math.max(1,topCount);
  for(let idx=0;idx<nPixels;idx++){
   const pOff=idx*3,pL=pixelsLab[pOff],pa=pixelsLab[pOff+1],pb=pixelsLab[pOff+2];
   let bestSq=Infinity;
   for(let k=0;k<uniqueFlat;k++){
    const aOff=k*3;
    const dL=pL-anchorsLab[aOff],da=pa-anchorsLab[aOff+1],db=pb-anchorsLab[aOff+2];
    const sq=dL*dL+da*da+db*db;
    if(sq<bestSq)bestSq=sq;
   }
   const d0=Math.sqrt(bestSq);
   minDist[idx]=d0<1e-5?0:d0;
  }
  for(let step=0;step<kFps;step++){
   let farthestIdx=0,farthestDist=minDist[0];
   for(let idx=1;idx<nPixels;idx++){
    const d=minDist[idx];
    if(d>farthestDist){farthestDist=d;farthestIdx=idx;}
   }
   const outOff=(kFlat+step)*3;
   const r=pixelsR[farthestIdx],g=pixelsG[farthestIdx],b=pixelsB[farthestIdx];
   out[outOff]=r<=0?0:r>=1?1:r;
   out[outOff+1]=g<=0?0:g>=1?1:g;
   out[outOff+2]=b<=0?0:b>=1?1:b;
   if(step+1<kFps){
    const cOff=farthestIdx*3,cL=pixelsLab[cOff],ca=pixelsLab[cOff+1],cb=pixelsLab[cOff+2];
    for(let idx=0;idx<nPixels;idx++){
     const pOff=idx*3;
     const dL=pixelsLab[pOff]-cL,da=pixelsLab[pOff+1]-ca,db=pixelsLab[pOff+2]-cb;
     const dNew=Math.sqrt(dL*dL+da*da+db*db);
     if(dNew<minDist[idx])minDist[idx]=dNew;
    }
   }
  }
  return out;
 }
 return {extract};
}

// --- Self-contained two-pass ONNX cascade engine (runs identically in Blob Worker or main thread) ---
function createCascadeEngine(hooks={}){
 const postStatus=hooks.postStatus||(()=>{});
 const postBackendLog=hooks.postBackendLog||(()=>{});
 const yieldStep=hooks.yieldStep||(()=>Promise.resolve());
 const importOrt=hooks.importOrt||(url=>import(url));

 let ort=null;
 let cfg=null;
 let runtimePromise=null;
 const modelBytesMap=new Map();
 const backendSessions=new Map();
 let verifiedBackend=null;

 function clamp01(v){return v<=0?0:v>=1?1:v;}
 function toByte(v){return Math.round(clamp01(v)*255);}
 function reflect(i,n){
  if(n===1)return 0;
  const p=2*(n-1);
  i=((i%p)+p)%p;
  return i<n?i:p-i;
 }
 function getPasses(c){
  if(c.pipeline==="two_pass_cascade"&&Array.isArray(c.passes)&&c.passes.length===2)return c.passes;
  return [{
   id:"pass1",
   label:c.model?.name||"model",
   onnx_file:c.onnx_file||"model.onnx",
   onnx_sha256:c.onnx_sha256||null,
   model:c.model,
   input_size:c.input_size,
   target_size:c.target_size,
   supports_polish:Boolean(c.supports_polish),
   default_polish:typeof c.default_polish==="number"?c.default_polish:1.0,
   requires_palette:Boolean(c.requires_palette),
   palette_size:c.palette_size||48,
   palette_fine_buckets:c.palette_fine_buckets!==false,
  }];
 }
 function makeBackendProbe(n,kind){
  const x=new Float32Array(3*n*n);
  for(let c=0;c<3;c++){
   for(let y=0;y<n;y++){
    for(let i=0;i<n;i++){
     const checker=(Math.floor(i/4)+Math.floor(y/4))%2;
     const base=kind===0?(checker?0.78:0.18):(i+2*y+c*13)%31<15?0.22:0.68;
     const noise=(((i*17+y*37+c*11+kind*23)%19)-9)/255;
     x[c*n*n+y*n+i]=clamp01(base+(c-1)*0.07+noise);
    }
   }
  }
  return x;
 }
 function compareFloats(a,b){
  if(a.length!==b.length)throw new Error("Tensor lengths differ");
  let sum=0,max=0,changed=0;
  for(let i=0;i<a.length;i++){
   if(!Number.isFinite(a[i])||!Number.isFinite(b[i]))throw new Error("Non-finite inference result");
   const d=Math.abs(a[i]-b[i])*255;
   sum+=d;
   if(d>max)max=d;
   if(d>=1)changed++;
  }
  return {mae:sum/a.length,max,changed};
 }
 function centerInput(x,n,t){
  const out=new Float32Array(3*t*t),before=Math.floor((n-t)/2);
  for(let c=0;c<3;c++){
   for(let y=0;y<t;y++){
    for(let i=0;i<t;i++){
     out[c*t*t+y*t+i]=x[c*n*n+(before+y)*n+before+i];
    }
   }
  }
  return out;
 }
 function formatDelta(d){return `MAE ${d.mae.toFixed(4)} /255; max ${d.max.toFixed(4)} /255`;}
 function gpuAdapterName(){
  const info=ort?.env?.webgpu?.adapter?.info;
  return info?.description||[info?.vendor,info?.architecture].filter(Boolean).join(" ")||"browser adapter";
 }
 async function loadRuntime(){
  if(!runtimePromise){
   runtimePromise=(async()=>{
    ort=await importOrt(ORT_URL);
    if(ort?.env?.wasm){
     ort.env.wasm.wasmPaths=ORT_WASM_PATHS;
     ort.env.wasm.numThreads=1;
    }
   })().catch(e=>{runtimePromise=null;throw e;});
  }
  await runtimePromise;
 }
 async function createBackendSession(kind,passId){
  const bytes=modelBytesMap.get(passId);
  if(!bytes)throw new Error(`Model bytes missing for ${passId}`);
  const candidate=await ort.InferenceSession.create(bytes.slice(0),{executionProviders:[kind]});
  if(kind==="webgpu"&&!ort.env?.webgpu?.device){
   await candidate.release?.();
   throw new Error("ONNX Runtime did not initialize a WebGPU device");
  }
  return candidate;
 }
 async function getBackend(kind,passId){
  await loadRuntime();
  const key=`${kind}:${passId}`;
  if(!backendSessions.has(key)){
   const promise=createBackendSession(kind,passId);
   backendSessions.set(key,promise);
   try{await promise;}catch(e){backendSessions.delete(key);throw e;}
  }
  return await backendSessions.get(key);
 }
 async function runSinglePassTensor(session,pass,inputPatch,extractor){
  const n=pass.input_size,t=pass.target_size;
  const feeds={},disposables=[];
  let result=null;
  try{
   const inputName=session.inputNames.includes("input")?"input":session.inputNames[0];
   const inTensor=new ort.Tensor("float32",inputPatch,[1,3,n,n]);
   feeds[inputName]=inTensor;disposables.push(inTensor);
   if(pass.requires_palette||session.inputNames.includes("palette")){
    const k=pass.palette_size||48;
    const fine=pass.palette_fine_buckets!==false;
    const pal=extractor.extract(inputPatch,n,n,k,fine);
    const palTensor=new ort.Tensor("float32",pal,[1,k,3]);
    feeds.palette=palTensor;disposables.push(palTensor);
   }
   if(session.inputNames.includes("polish")){
    const polishVal=typeof pass.default_polish==="number"?pass.default_polish:1.0;
    const polishTensor=new ort.Tensor("float32",Float32Array.of(polishVal),[1,1,1,1]);
    feeds.polish=polishTensor;disposables.push(polishTensor);
   }
   result=await session.run(feeds);
   const output=result[session.outputNames[0]];
   if(output.dims.join(",")!==[1,3,t,t].join(","))throw new Error(`Unexpected ${pass.id} output shape: ${output.dims.join(",")}`);
   return Float32Array.from(await output.getData());
  }finally{
   for(const d of disposables)d.dispose?.();
   if(result)for(const v of Object.values(result))v.dispose?.();
  }
 }
 async function verifyBackends(force){
  if(verifiedBackend&&!force){
   return {selected:verifiedBackend,provider:verifiedBackend==="webgpu"?`WebGPU · ${gpuAdapterName()}`:"WASM CPU"};
  }
  const passes=getPasses(cfg);
  const extractor=createPaletteExtractor(Math.max(...passes.map(p=>p.input_size*p.input_size)));
  const sequence=[0,1,0];
  const lines=[];
  function log(line){lines.push(line);postBackendLog(lines.slice());}
  const cpuReferences=new Map();
  for(const pass of passes){
   const n=pass.input_size,t=pass.target_size;
   const probes=[makeBackendProbe(n,0),makeBackendProbe(n,1)];
   const cpu=await getBackend("wasm",pass.id);
   const ref=[];
   for(const idx of sequence){
    postStatus(`Checking WASM CPU · ${pass.id} (${ref.length+1} / 3)`);
    const out=await runSinglePassTensor(cpu,pass,probes[idx].slice(),extractor);
    ref.push(out);
    log(`[${pass.id}] WASM CPU ${ref.length} (input ${idx?"B":"A"}) vs input: ${formatDelta(compareFloats(out,centerInput(probes[idx],n,t)))}`);
    await yieldStep();
   }
   const cpuRepeat=compareFloats(ref[0],ref[2]);
   log(`[${pass.id}] WASM A/A repeat: ${formatDelta(cpuRepeat)}`);
   if(cpuRepeat.max>0.1)throw new Error(`WASM CPU output not repeatable on ${pass.id}`);
   cpuReferences.set(pass.id,{probes,ref});
  }
  if(!globalThis.navigator?.gpu){
   log("WebGPU unavailable. Selected WASM CPU.");
   verifiedBackend="wasm";
   return {selected:"wasm",provider:"WASM CPU"};
  }
  let allPassed=true;
  try{
   let adapterLogged=false;
   for(const pass of passes){
    const n=pass.input_size,t=pass.target_size;
    const {probes,ref}=cpuReferences.get(pass.id);
    const gpu=await getBackend("webgpu",pass.id);
    if(!adapterLogged){
     log(`WebGPU adapter: ${gpuAdapterName()} · storage buffers per shader stage: ${ort.env.webgpu.device.limits?.maxStorageBuffersPerShaderStage??"n/a"}`);
     adapterLogged=true;
    }
    const outputs=[];
    for(let k=0;k<sequence.length;k++){
     const idx=sequence[k];
     postStatus(`Checking WebGPU · ${pass.id} (${k+1} / 3)`);
     const out=await runSinglePassTensor(gpu,pass,probes[idx].slice(),extractor);
     outputs.push(out);
     const delta=compareFloats(out,ref[k]);
     log(`[${pass.id}] WebGPU ${k+1} (input ${idx?"B":"A"}) vs input: ${formatDelta(compareFloats(out,centerInput(probes[idx],n,t)))}`);
     log(`  [${pass.id}] WebGPU vs WASM: ${formatDelta(delta)}`);
     if(delta.max>0.5||delta.mae>0.05)allPassed=false;
     await yieldStep();
    }
    const repeat=compareFloats(outputs[0],outputs[2]);
    log(`[${pass.id}] WebGPU A/A repeat: ${formatDelta(repeat)}`);
    if(repeat.max>0.1)allPassed=false;
   }
   verifiedBackend=allPassed?"webgpu":"wasm";
   log(allPassed?`PASS · WebGPU agrees with WASM on all ${passes.length} pass graph(s).`:"MISMATCH · WebGPU rejected, using WASM CPU instead.");
  }catch(e){
   log(`WebGPU test failed: ${e.message||String(e)}`);
   verifiedBackend="wasm";
   log("Selected WASM CPU.");
  }
  return {selected:verifiedBackend,provider:verifiedBackend==="webgpu"?`WebGPU · ${gpuAdapterName()}`:"WASM CPU"};
 }
 function tileHasVisiblePixels(rgba,w,h,x,y,t){
  const bh=Math.min(t,h-y),bw=Math.min(t,w-x);
  for(let j=0;j<bh;j++){
   for(let i=0;i<bw;i++){
    if(rgba[((y+j)*w+x+i)*4+3])return true;
   }
  }
  return false;
 }
 function recordFloatDelta(stats,inputRgba,pos,r,g,b){
  if(!Number.isFinite(r)||!Number.isFinite(g)||!Number.isFinite(b))throw new Error("Neural output contains non-finite values");
  if(inputRgba[pos+3]){
   const dr=Math.abs(r*255-inputRgba[pos]);
   const dg=Math.abs(g*255-inputRgba[pos+1]);
   const db=Math.abs(b*255-inputRgba[pos+2]);
   const max=Math.max(dr,dg,db);
   stats.absSum+=dr+dg+db;
   stats.visible++;
   if(max>stats.maxDelta)stats.maxDelta=max;
   if(max>1e-3)stats.changed++;
   if(max>=1)stats.changedByOne++;
  }
 }
 function cancelErr(){
  const err=new Error("Cancelled");
  err.cancelled=true;
  return err;
 }
 async function runInference({width,height,rgba,backendChoice,isCancelled=()=>false}){
  if(isCancelled())throw cancelErr();
  const passes=getPasses(cfg);
  const selectedInfo=backendChoice==="wasm"?(await loadRuntime(),{selected:"wasm",provider:"WASM CPU"}):await verifyBackends(false);
  if(isCancelled())throw cancelErr();
  if(backendChoice==="webgpu"&&selectedInfo.selected!=="webgpu"){
   throw new Error("WebGPU verification failed. See Backend verification, or choose Auto to restore on CPU.");
  }
  const selected=selectedInfo.selected;
  const provider=selectedInfo.provider;
  const sessions=[];
  for(const pass of passes){
   if(isCancelled())throw cancelErr();
   sessions.push(await getBackend(selected,pass.id));
  }
  if(isCancelled())throw cancelErr();
  const extractor=createPaletteExtractor(Math.max(...passes.map(p=>p.input_size*p.input_size)));
  const stats={visible:0,changed:0,changedByOne:0,absSum:0,maxDelta:0,tiles:0,milliseconds:0,activeTiles:0};
  let currentCanvas=new Float32Array(width*height*3);
  for(let idx=0;idx<width*height;idx++){
   const p4=idx*4,p3=idx*3;
   currentCanvas[p3]=rgba[p4]/255;
   currentCanvas[p3+1]=rgba[p4+1]/255;
   currentCanvas[p3+2]=rgba[p4+2]/255;
  }
  const totalPasses=passes.length;
  for(let passIdx=0;passIdx<totalPasses;passIdx++){
   const pass=passes[passIdx],session=sessions[passIdx];
   const n=pass.input_size,t=pass.target_size,before=Math.floor((n-t)/2);
   const totalTiles=Math.ceil(width/t)*Math.ceil(height/t);
   const isFinalPass=passIdx===totalPasses-1;
   const nextCanvas=currentCanvas.slice();
   const patch=new Float32Array(3*n*n);
   let done=0;
   for(let y=0;y<height;y+=t){
    for(let x=0;x<width;x+=t){
     if(isCancelled())throw cancelErr();
     if(!tileHasVisiblePixels(rgba,width,height,x,y,t)){done++;continue;}
     const plane=n*n;
     for(let j=0;j<n;j++){
      const ry=reflect(y+j-before,height),rowOff=ry*width,jOff=j*n;
      for(let i=0;i<n;i++){
       const rx=reflect(x+i-before,width),src=(rowOff+rx)*3,dst=jOff+i;
       patch[dst]=currentCanvas[src];
       patch[plane+dst]=currentCanvas[src+1];
       patch[2*plane+dst]=currentCanvas[src+2];
      }
     }
     const activeBefore=stats.changedByOne;
     const started=globalThis.performance?performance.now():Date.now();
     const outTile=await runSinglePassTensor(session,pass,patch,extractor);
     stats.tiles++;
     stats.milliseconds+=(globalThis.performance?performance.now():Date.now())-started;
     const bh=Math.min(t,height-y),bw=Math.min(t,width-x),tPlane=t*t;
     for(let j=0;j<bh;j++){
      for(let i=0;i<bw;i++){
       const tileIdx=j*t+i;
       const r=clamp01(outTile[tileIdx]);
       const g=clamp01(outTile[tPlane+tileIdx]);
       const b=clamp01(outTile[2*tPlane+tileIdx]);
       const pxIdx=(y+j)*width+(x+i),dst3=pxIdx*3;
       nextCanvas[dst3]=r;nextCanvas[dst3+1]=g;nextCanvas[dst3+2]=b;
       if(isFinalPass)recordFloatDelta(stats,rgba,pxIdx*4,r,g,b);
      }
     }
     if(isFinalPass&&stats.changedByOne>activeBefore)stats.activeTiles++;
     done++;
     const overallPct=Math.round(((passIdx+done/totalTiles)/totalPasses)*100);
     const stageTag=totalPasses>1?`Pass ${passIdx+1}/${totalPasses} (${pass.label}) · ${done}/${totalTiles} tiles · ${overallPct}%`:`Neural restoration · ${done} / ${totalTiles} tiles`;
     postStatus(`${stageTag} · ${provider}`);
     await yieldStep();
    }
   }
   currentCanvas=nextCanvas;
  }
  const outRgba=new Uint8ClampedArray(width*height*4);
  for(let idx=0;idx<width*height;idx++){
   const p4=idx*4,p3=idx*3;
   outRgba[p4]=toByte(currentCanvas[p3]);
   outRgba[p4+1]=toByte(currentCanvas[p3+1]);
   outRgba[p4+2]=toByte(currentCanvas[p3+2]);
   outRgba[p4+3]=rgba[p4+3];
  }
  return {outRgba,stats,provider};
 }
 function init(newConfig,buffersObj){
  cfg=newConfig;
  modelBytesMap.clear();
  backendSessions.clear();
  verifiedBackend=null;
  if(buffersObj){
   for(const [k,buf] of Object.entries(buffersObj)){
    if(buf)modelBytesMap.set(k,buf);
   }
  }
 }
 return {init,verifyBackends,runInference};
}

function workerBootstrapMain(workerSelf,customImportOrt){
 let activeRunId=0,cancelledRunId=0;
 const engine=createCascadeEngine({
  postStatus:text=>workerSelf.postMessage({type:"status",text}),
  postBackendLog:lines=>workerSelf.postMessage({type:"backend_log",lines}),
  importOrt:customImportOrt,
 });
 workerSelf.onmessage=async event=>{
  const msg=event.data;
  try{
   if(msg.type==="init"){
    engine.init(msg.config,msg.modelBuffers);
    workerSelf.postMessage({type:"ready",id:msg.id});
    return;
   }
   if(msg.type==="cancel"){
    cancelledRunId=msg.runId||activeRunId;
    return;
   }
   if(msg.type==="verify_backends"){
    const res=await engine.verifyBackends(Boolean(msg.force));
    workerSelf.postMessage({type:"verify_result",id:msg.id,...res});
    return;
   }
   if(msg.type==="infer"){
    activeRunId=msg.id;
    const runId=msg.id;
    const rgba=new Uint8ClampedArray(msg.rgbaBuffer);
    const res=await engine.runInference({
     width:msg.width,
     height:msg.height,
     rgba,
     backendChoice:msg.backendChoice,
     isCancelled:()=>cancelledRunId===runId,
    });
    workerSelf.postMessage(
     {type:"infer_result",id:msg.id,width:msg.width,height:msg.height,rgbaBuffer:res.outRgba.buffer,stats:res.stats,provider:res.provider},
     [res.outRgba.buffer]
    );
   }
  }catch(e){
   workerSelf.postMessage({
    type:"error",
    id:msg.id,
    cancelled:Boolean(e?.cancelled||e?.message==="Cancelled"),
    message:e?.message||String(e),
   });
  }
 };
}

function buildWorkerSource(){
 return [
  `const NUM_FINE_BUCKETS = ${NUM_FINE_BUCKETS};`,
  `const NUM_COARSE_BUCKETS = ${NUM_COARSE_BUCKETS};`,
  `const ORT_URL = ${JSON.stringify(ORT_URL)};`,
  `const ORT_WASM_PATHS = ${JSON.stringify(ORT_WASM_PATHS)};`,
  roundHalfToEven.toString(),
  srgbToLinearScalar.toString(),
  rgbToOklabTriple.toString(),
  createPaletteExtractor.toString(),
  createCascadeEngine.toString(),
  workerBootstrapMain.toString(),
  "workerBootstrapMain(self);",
 ].join("\n\n");
}

function getConfigPasses(c){
 if(c.pipeline==="two_pass_cascade"&&Array.isArray(c.passes)&&c.passes.length===2)return c.passes;
 return [{id:"pass1",onnx_file:c.onnx_file||"model.onnx",onnx_sha256:c.onnx_sha256||null}];
}

function createCascadeDispatcher(options={}){
 const onStatus=options.onStatus||(()=>{});
 const onBackendLog=options.onBackendLog||(()=>{});
 const yieldStep=options.yieldStep||(()=>new Promise(r=>setTimeout(r,0)));
 const fetchAsset=options.fetchAsset||((p,init)=>fetchSpaceAsset(p,init));
 const createWorker=options.createWorker||(source=>{
  if(typeof Worker!=="function"||typeof Blob!=="function"||!globalThis.URL?.createObjectURL)return null;
  const blobUrl=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
  try{
   const w=new Worker(blobUrl,{type:"module"});
   w._blobUrl=blobUrl;
   return w;
  }catch(e){
   URL.revokeObjectURL(blobUrl);
   throw e;
  }
 });
 const importOrt=options.importOrt;

 let cachedModelBuffers=null;
 let modelBuffersPromise=null;
 let worker=null,workerReady=null,workerDisabled=false,nextReqId=1;
 const pendingReqs=new Map();
 let mainEngine=null,mainRunSeq=0,mainActiveRun=0,mainCancelledRun=0;
 let activeInferToken=null;

 function makeCancelError(){
  const err=new Error("Cancelled");
  err.cancelled=true;
  return err;
 }

 function createCancelToken(){
  let rejectCancel=null;
  const abortPromise=new Promise((_,reject)=>{rejectCancel=reject;});
  abortPromise.catch(()=>{});
  const token={
   cancelled:false,
   controller:typeof AbortController==="function"?new AbortController():null,
   workerReqId:0,
   abortPromise,
   cancel(){
    if(token.cancelled)return;
    token.cancelled=true;
    try{token.controller?.abort();}catch{}
    rejectCancel?.(makeCancelError());
   },
  };
  return token;
 }

 async function raceWithCancel(promise,token){
  if(!token)return await promise;
  if(token.cancelled)throw makeCancelError();
  const res=await Promise.race([promise,token.abortPromise]);
  if(token.cancelled)throw makeCancelError();
  return res;
 }

 async function loadModelBuffers(cfg,token=null){
  if(token?.cancelled)throw makeCancelError();
  if(cachedModelBuffers)return cachedModelBuffers;
  if(!modelBuffersPromise){
   const fetchSignal=token?.controller?.signal;
   const loadPromise=(async()=>{
    const passes=getConfigPasses(cfg);
    const buffers={};
    for(let i=0;i<passes.length;i++){
     if(token?.cancelled)throw makeCancelError();
     const pass=passes[i];
     onStatus(`Downloading ${pass.onnx_file} (${i+1} / ${passes.length})…`);
     const fetchInit=fetchSignal?{cache:"no-cache",signal:fetchSignal}:{cache:"no-cache"};
     let response;
     try{
      response=await raceWithCancel(fetchAsset("./"+pass.onnx_file.replace(/^\.\//,""),fetchInit),token);
     }catch(e){
      if(token?.cancelled||e?.name==="AbortError")throw makeCancelError();
      throw e;
     }
     if(!response.ok)throw new Error(`Exported model ${pass.onnx_file} not available (${response.status})`);
     let bytes;
     try{
      bytes=await raceWithCancel(response.arrayBuffer(),token);
     }catch(e){
      if(token?.cancelled||e?.name==="AbortError")throw makeCancelError();
      throw e;
     }
     if(pass.onnx_sha256&&globalThis.crypto?.subtle){
      const hash=Array.from(new Uint8Array(await raceWithCancel(crypto.subtle.digest("SHA-256",bytes),token))).map(v=>v.toString(16).padStart(2,"0")).join("");
      if(hash!==pass.onnx_sha256)throw new Error(`Downloaded ONNX checksum for ${pass.onnx_file} does not match config`);
     }
     buffers[pass.id]=bytes;
    }
    cachedModelBuffers=buffers;
    return buffers;
   })().catch(e=>{
    if(modelBuffersPromise===loadPromise)modelBuffersPromise=null;
    throw e;
   });
   modelBuffersPromise=loadPromise;
  }
  return await raceWithCancel(modelBuffersPromise,token);
 }

 function teardownWorker(){
  if(worker){
   const blobUrl=worker._blobUrl;
   try{worker.terminate?.();}catch{}
   if(blobUrl&&globalThis.URL?.revokeObjectURL)URL.revokeObjectURL(blobUrl);
  }
  worker=null;workerReady=null;
 }

 function callWorker(payload,transfer=[],onId=null){
  const id=nextReqId++;
  if(onId)onId(id);
  return new Promise((resolve,reject)=>{
   pendingReqs.set(id,{resolve,reject});
   try{
    worker.postMessage({...payload,id},transfer);
   }catch(e){
    pendingReqs.delete(id);
    const err=new Error(e?.message||"Worker postMessage failed");
    err.workerCrashed=true;
    reject(err);
   }
  });
 }

 async function ensureWorker(cfg,buffers){
  if(workerDisabled)return false;
  if(!worker){
   try{
    worker=createWorker(buildWorkerSource());
   }catch(e){
    console.warn("Blob Web Worker unavailable; falling back to main-thread async inference.",e);
    workerDisabled=true;
    return false;
   }
   if(!worker){
    workerDisabled=true;
    return false;
   }
   worker.onmessage=event=>{
    const msg=event.data;
    if(msg.type==="status"){onStatus(msg.text);return;}
    if(msg.type==="backend_log"){onBackendLog(msg.lines);return;}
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
   worker.onerror=err=>{
    console.warn("Web Worker failed; falling back to main-thread async inference.",err);
    const crash=new Error(err?.message||"Worker crashed");
    crash.workerCrashed=true;
    for(const [,entry] of pendingReqs)entry.reject(crash);
    pendingReqs.clear();
    teardownWorker();
    workerDisabled=true;
   };
  }
  if(!workerReady){
   const cloned={};
   const transfers=[];
   for(const [k,buf] of Object.entries(buffers)){
    const copy=buf.slice(0);
    cloned[k]=copy;
    transfers.push(copy);
   }
   workerReady=callWorker({type:"init",config:cfg,modelBuffers:cloned},transfers);
  }
  try{
   await workerReady;
   return true;
  }catch(e){
   if(e?.workerCrashed){
    workerDisabled=true;
    teardownWorker();
    return false;
   }
   throw e;
  }
 }

 function ensureMainEngine(cfg,buffers){
  if(!mainEngine){
   mainEngine=createCascadeEngine({
    postStatus:onStatus,
    postBackendLog:onBackendLog,
    yieldStep,
    importOrt,
   });
   mainEngine.init(cfg,buffers);
  }
  return mainEngine;
 }

 async function verifyBackends(cfg,force=false){
  const buffers=await loadModelBuffers(cfg);
  if(await ensureWorker(cfg,buffers)){
   try{
    return await callWorker({type:"verify_backends",force:Boolean(force)});
   }catch(e){
    if(!e?.workerCrashed)throw e;
   }
  }
  return await ensureMainEngine(cfg,buffers).verifyBackends(Boolean(force));
 }

 async function infer(cfg,{width,height,rgba,backendChoice}){
  const token=createCancelToken();
  activeInferToken=token;
  try{
   const buffers=await loadModelBuffers(cfg,token);
   if(token.cancelled)throw makeCancelError();
   const workerOk=await raceWithCancel(ensureWorker(cfg,buffers),token);
   if(token.cancelled)throw makeCancelError();
   if(workerOk){
    try{
     const inputCopy=new Uint8ClampedArray(rgba);
     return await callWorker(
      {type:"infer",width,height,rgbaBuffer:inputCopy.buffer,backendChoice},
      [inputCopy.buffer],
      id=>{token.workerReqId=id;}
     );
    }catch(e){
     if(token.cancelled)throw makeCancelError();
     if(!e?.workerCrashed)throw e;
    }
   }
   if(token.cancelled)throw makeCancelError();
   const engine=ensureMainEngine(cfg,buffers);
   const runId=++mainRunSeq;
   mainActiveRun=runId;
   const res=await engine.runInference({
    width,
    height,
    rgba:new Uint8ClampedArray(rgba),
    backendChoice,
    isCancelled:()=>token.cancelled||mainCancelledRun===runId,
   });
   return {width,height,rgbaBuffer:res.outRgba.buffer,stats:res.stats,provider:res.provider};
  }finally{
   if(activeInferToken===token)activeInferToken=null;
  }
 }

 function cancel(){
  if(activeInferToken){
   activeInferToken.cancel();
   if(worker&&!workerDisabled){
    try{worker.postMessage({type:"cancel",runId:activeInferToken.workerReqId||undefined});}catch{}
   }
  }else if(worker&&!workerDisabled){
   try{worker.postMessage({type:"cancel"});}catch{}
  }
  if(mainActiveRun){
   mainCancelledRun=mainActiveRun;
  }
 }

 return {verifyBackends,infer,cancel,isWorkerDisabled:()=>workerDisabled};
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

const dispatcher=createCascadeDispatcher({
 onStatus:status,
 onBackendLog:lines=>{
  const report=$("backend-report"),out=$("backend-results");
  if(report&&out){report.hidden=false;report.open=true;out.textContent=lines.join("\n");}
 },
 yieldStep:yieldUI,
});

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
  const res=await dispatcher.verifyBackends(config,true);
  status("Backend test complete · Auto will use "+(res.selected==="webgpu"?"WebGPU":"WASM CPU"));
 }catch(e){console.error(e);status("Backend test failed: "+e.message);}
 finally{busy=false;toolbarIds.forEach((id,i)=>$(id).disabled=before[i]);}
};

let runCancelRequested=false;
$("cancel")?.addEventListener("click",()=>{
 if(busy){
  runCancelRequested=true;
  dispatcher.cancel();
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
 runCancelRequested=false;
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
  if(runCancelRequested){const e=new Error("Cancelled");e.cancelled=true;throw e;}
  status("Loading neural cascade…");await yieldUI();
  if(runCancelRequested){const e=new Error("Cancelled");e.cancelled=true;throw e;}
  let rgb=sampled,stats={visible:0,changed:0,changedByOne:0,absSum:0,maxDelta:0,tiles:0,milliseconds:0,activeTiles:0};
  if(visible){
   const res=await dispatcher.infer(config,{
    width:sampled.width,
    height:sampled.height,
    rgba:sampled.data,
    backendChoice:$("backend").value,
   });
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
  let r=await fetchSpaceAsset("./config.json",{cache:"no-cache"});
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
