"use strict";
const $ = id => document.getElementById(id);
const state = { file: null, profile: null, report: null, model: null, predictionFile: null, prediction: null, busy: false, version: 0 };
const modelOptions = {
  classification: ["Compare automatically","Random Forest","Logistic Regression","Decision Tree"],
  regression: ["Compare automatically","Linear Regression","Ridge Regression","Random Forest"],
  clustering: ["K-Means"]
};
const palette = ["#3167ea","#12a685","#e59635","#8b5cd6","#d95f81","#2f98aa","#775341","#a3a52a","#bd3b26","#52617c"];
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = String(text);
  if (cls) n.className = cls;
  return n;
}
function message(id,text,kind="") {
  const n=$(id);n.textContent=text;n.hidden=!text;n.className="message"+(kind?" "+kind:"");
}
function setTag(id,text,ready=false){ const n=$(id);n.textContent=text;n.className="tag"+(ready?" ready":""); }
function format(v) {
  if(v===null||v===undefined) return "N/A";
  if(typeof v!=="number") return String(v);
  return v.toLocaleString("en-US",{maximumFractionDigits:4});
}
function table(id, headers, rows) {
  const container=typeof id==="string"?$(id):id;
  const t=node("table"), head=node("thead"), tr=node("tr"), body=node("tbody");
  headers.forEach(h=>{const th=node("th",h);th.scope="col";tr.append(th);});
  head.append(tr);t.append(head);
  rows.forEach(row=>{const r=node("tr");row.forEach(v=>r.append(node("td",v===null?"":format(v))));body.append(r);});
  t.append(body);container.replaceChildren(t);return t;
}
function kpis(id, entries) {
  $(id).replaceChildren(...entries.map(([name,value])=>{
    const card=node("div",undefined,"metric");card.append(node("span",name),node("strong",format(value)));return card;
  }));
}
function download(data,name,type="text/csv;charset=utf-8") {
  const blob=data instanceof Blob?data:new Blob([data],{type});
  const url=URL.createObjectURL(blob), a=node("a");a.href=url;a.download=name;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);
}
async function api(url, form) {
  const res=await fetch(url,{method:"POST",body:form});
  let data;
  try{data=await res.json();}catch{throw new Error(res.status===413?"File exceeds the server size limit.":"Server could not complete the request. Try a smaller dataset.");}
  if(!res.ok) throw new Error(data.error||"Request failed.");
  return data;
}
function selectedTask(){return document.querySelector('input[name="task"]:checked').value;}
function setSelect(id, options, preferred) {
  const el=$(id);el.replaceChildren(...options.map(o=>{const n=node("option",o);n.value=o;return n;}));
  if(options.includes(preferred))el.value=preferred;
}
function selectedFeatures(){return [...$("features").querySelectorAll("input:checked")].map(n=>n.value);}
function showFeatures(keep=null){
  if(!state.profile)return;
  const target=selectedTask()==="clustering"?null:$("target").value;
  $("features").replaceChildren(...state.profile.profile.filter(p=>p.name!==target).map(p=>{
    const label=node("label"), i=node("input");i.type="checkbox";i.value=p.name;
    i.checked=keep?keep.includes(p.name):p.unique>1;
    label.append(i,node("span",p.name));return label;
  }));
}
function taskChanged(sampleTarget) {
  const task=selectedTask(), clustering=task==="clustering";
  const prev=$("target").value;
  $("target-wrap").hidden=clustering;$("split-wrap").hidden=clustering;$("cluster-wrap").hidden=!clustering;
  $("method-note").textContent=clustering?"Numeric scaling and categorical encoding are fitted on all selected rows. Clusters are evaluated internally, not on a labeled test set.":"Preprocessing is fitted within training folds; the test set is reserved for final evaluation.";
  setSelect("model",modelOptions[task],"Compare automatically");
  if(state.profile){
    const cols=state.profile.profile.map(p=>p.name);
    setSelect("target",cols,sampleTarget||prev||cols.at(-1));
    showFeatures();
  }
}
function busy(value) {
  state.busy=value;
  $("train-controls").disabled=value||!state.profile;
  $("dataset-file").disabled=value;
  document.querySelectorAll(".sample").forEach(b=>b.disabled=value);
  $("model-file").disabled=value;$("predict-file").disabled=value;
  $("use-training").disabled=value||!state.file;
  $("predict").disabled=value||!state.model||!state.predictionFile;
}
function resetResults() {
  state.report=null;$("results").hidden=true;$("empty-results").hidden=false;
  $("download-model").disabled=true;$("download-report").disabled=true;
}
async function loadDataset(file,sampleTask){
  if(state.busy||!file)return;
  if(!file.name.toLowerCase().endsWith(".csv")){message("dataset-message","Please choose a CSV file.","error");return;}
  if(file.size>1800000){message("dataset-message","CSV exceeds 1.8 MB.","error");return;}
  busy(true);message("dataset-message","Profiling dataset…");
  try{
    const form=new FormData();form.append("dataset",file);
    const p=await api("/api/profile",form);
    state.file=file;state.profile=p;state.version++;resetResults();
    $("profile").hidden=false;$("dataset-name").textContent=file.name;
    kpis("profile-kpis",[["Rows",p.rows],["Columns",p.columns],["Missing cells",p.missing],["Duplicate rows",p.duplicates]]);
    table("profile-table",["Column","Inferred type","Missing","Unique"],p.profile.map(c=>[c.name,c.type,c.missing,c.unique]));
    table("data-preview",p.profile.map(c=>c.name),p.preview);
    if(sampleTask)document.querySelector('input[name="task"][value="'+sampleTask+'"]').checked=true;
    taskChanged(sampleTask==="classification"?"Churn":sampleTask==="regression"?"PriceIndex":undefined);
    setTag("dataset-state","Dataset ready",true);setTag("training-state","Ready to configure",true);
    message("dataset-message","Dataset loaded. Review the profile and configure your model.","success");
    message("train-message","");
  }catch(e){message("dataset-message",e.message,"error");}
  finally{$("dataset-file").value="";busy(false);}
}
$("dataset-file").addEventListener("change",e=>loadDataset(e.target.files[0]));
["dragenter","dragover"].forEach(ev=>$("dropzone").addEventListener(ev,e=>{e.preventDefault();$("dropzone").classList.add("dragging");}));
["dragleave","drop"].forEach(ev=>$("dropzone").addEventListener(ev,e=>{e.preventDefault();$("dropzone").classList.remove("dragging");if(ev==="drop")loadDataset(e.dataTransfer.files[0]);}));
document.querySelectorAll(".sample").forEach(b=>b.addEventListener("click",async()=>{
  if(state.busy)return;
  try{
    const task=b.dataset.task;
    const res=await fetch("/api/sample/"+task);
    if(!res.ok)throw new Error("Sample could not be loaded.");
    await loadDataset(new File([await res.blob()],task+"-demo.csv",{type:"text/csv"}),task);
  }catch(e){message("dataset-message",e.message,"error");}
}));
document.querySelectorAll('input[name="task"]').forEach(r=>r.addEventListener("change",()=>taskChanged()));
$("target").addEventListener("change",()=>showFeatures());
$("all-features").addEventListener("click",()=>{
  const items=[...$("features").querySelectorAll("input")],all=items.every(i=>i.checked);
  items.forEach(i=>i.checked=!all);$("all-features").textContent=all?"Select all":"Clear all";
});
setSelect("clusters",Array.from({length:9},(_,i)=>String(i+2)),"3");
taskChanged();
$("download-dataset").addEventListener("click",()=>state.file&&download(state.file,state.file.name));
$("train").addEventListener("click",async()=>{
  if(state.busy||!state.file)return;
  const features=selectedFeatures(),task=selectedTask();
  if(!features.length){message("train-message","Select at least one input feature.","error");return;}
  const config={task,target:task==="clustering"?null:$("target").value,model:$("model").value,features,test_pct:Number($("split").value),clusters:Number($("clusters").value)};
  const form=new FormData();form.append("dataset",state.file);form.append("config",JSON.stringify(config));
  busy(true);$("train").textContent="Training…";setTag("training-state","Training in progress");
  message("train-message","Fitting preprocessing and models. Larger datasets may take a moment.");
  try{
    const report=await api("/api/train",form);
    state.report=report;state.prediction=null;$("predictions").hidden=true;
    if(report.artifact){
      const data=Uint8Array.from(atob(report.artifact),c=>c.charCodeAt(0));
      state.model=new File([data],"ml-studio-"+report.task+".mlmodel",{type:"application/octet-stream"});
      $("model-file").value="";$("model-info").textContent=state.model.name+" · Ready for prediction";
      $("download-model").disabled=false;
    }else { $("download-model").disabled=true; state.model=null; $("model-file").value=""; $("model-info").textContent="No model was exported for this run. Upload a compatible signed model to predict."; }
    renderReport(report);
    setTag("training-state","Training complete",true);message("train-message","Training complete. Review your results below.","success");
    $("evaluation").scrollIntoView({behavior:"smooth",block:"start"});
  }catch(e){setTag("training-state","Training incomplete");message("train-message",e.message,"error");}
  finally{$("train").textContent="Train model →";busy(false);}
});
function barList(container, values, max=1) {
  container.replaceChildren(...values.map(v=>{
    const row=node("div",undefined,"bar-row"), track=node("div",undefined,"bar-track"), fill=node("div",undefined,"bar-fill");
    fill.style.width=Math.max(0,Math.min(100,(v.value/max)*100))+"%";
    track.append(fill);row.append(node("span",v.feature),track,node("span",format(v.value)));return row;
  }));
}
function plot(points, regression) {
  const wrap=node("div",undefined,"chart-panel");
  wrap.append(node("h3",regression?"Held-out actual vs predicted":"Cluster projection"),node("p",regression?"Each point is a held-out row (up to 300). The diagonal indicates a perfect prediction.":"2D PCA projection of up to 500 rows; distance is approximate in this view.","muted"));
  const canvas=node("canvas");canvas.setAttribute("role","img");
  canvas.setAttribute("aria-label",regression?"Scatter plot of actual versus predicted values":"Scatter plot of PCA coordinates colored by cluster");wrap.append(canvas);
  const chartData=points.filter(p=>Number.isFinite(regression?p.actual:p.x)&&Number.isFinite(regression?p.predicted:p.y));
  if(!chartData.length)return wrap;
  const draw=()=>{
    const w=canvas.clientWidth,h=250,dpr=window.devicePixelRatio||1;
    if(w<30)return;canvas.width=w*dpr;canvas.height=h*dpr;
    const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
    const X=p=>regression?p.actual:p.x,Y=p=>regression?p.predicted:p.y;
    let minX=Math.min(...chartData.map(X)),maxX=Math.max(...chartData.map(X)),minY=Math.min(...chartData.map(Y)),maxY=Math.max(...chartData.map(Y));
    if(regression){minX=minY=Math.min(minX,minY);maxX=maxY=Math.max(maxX,maxY);}
    if(minX===maxX){minX--;maxX++;}if(minY===maxY){minY--;maxY++;}
    const pad=0.05;let dx=maxX-minX,dy=maxY-minY;minX-=dx*pad;maxX+=dx*pad;minY-=dy*pad;maxY+=dy*pad;
    const left=62,right=16,top=10,bottom=39,cw=w-left-right,ch=h-top-bottom;
    const xp=x=>left+(x-minX)/(maxX-minX)*cw,yp=y=>top+(maxY-y)/(maxY-minY)*ch;
    ctx.font="10px system-ui";ctx.fillStyle="#64748b";ctx.strokeStyle="#e0e6ef";ctx.lineWidth=1;
    for(let i=0;i<=4;i++){
      const x=left+i*cw/4,y=top+i*ch/4;
      ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,top+ch);ctx.moveTo(left,y);ctx.lineTo(left+cw,y);ctx.stroke();
      ctx.textAlign="center";ctx.fillText(format(minX+(maxX-minX)*i/4),x,h-bottom+14);
      ctx.textAlign="right";ctx.fillText(format(maxY-(maxY-minY)*i/4),left-6,y+4);
    }
    if(regression){ctx.strokeStyle="#8b9ab7";ctx.setLineDash([5,5]);ctx.beginPath();ctx.moveTo(xp(minX),yp(minX));ctx.lineTo(xp(maxX),yp(maxX));ctx.stroke();ctx.setLineDash([]);}
    for(const p of chartData){ctx.fillStyle=regression?"#3167ea":palette[p.cluster%palette.length];ctx.globalAlpha=.68;ctx.beginPath();ctx.arc(xp(X(p)),yp(Y(p)),3.5,0,Math.PI*2);ctx.fill();}
    ctx.globalAlpha=1;ctx.textAlign="center";ctx.fillStyle="#42516b";ctx.fillText(regression?"Actual":"Principal component 1",left+cw/2,h-4);
    ctx.save();ctx.translate(10,top+ch/2);ctx.rotate(-Math.PI/2);ctx.fillText(regression?"Predicted":"Principal component 2",0,0);ctx.restore();
  };
  requestAnimationFrame(draw);if(typeof ResizeObserver!=="undefined"){const monitor=new ResizeObserver(draw);monitor.observe(canvas);}
  return wrap;
}
function renderReport(r) {
  $("empty-results").hidden=true;$("results").hidden=false;$("download-report").disabled=false;
  $("winner").textContent=r.model;$("run-meta").textContent=r.task==="clustering"?r.train_rows+" rows clustered · "+Object.keys(r.features).length+" features":r.train_rows+" training rows · "+r.test_rows+" held-out rows · "+r.cv_folds+"-fold CV";
  $("winner-label").textContent=r.comparison.length>1?"BEST CROSS-VALIDATED MODEL":"SELECTED MODEL";
  $("warnings").replaceChildren(...r.warnings.map(w=>node("div",w,"warning")));
  const pctNames=["Accuracy","Balanced accuracy","Macro F1","Baseline accuracy"];
  kpis("result-metrics",Object.entries(r.metrics).map(([k,v])=>[k,pctNames.includes(k)?(v*100).toFixed(2)+"%":v]));
  $("comparison").hidden=!r.comparison.length;
  if(r.comparison.length){
    $("cv-note").textContent=r.cv_folds+"-fold CV · "+r.cv_metric;
    table("compare-table",["Model","Mean CV score","Std. deviation"],r.comparison.map(c=>[c.model,c.score,c.std]));
  }
  const visual=$("visualization");visual.replaceChildren();
  if(r.task==="classification"){
    const wrap=node("div",undefined,"chart-panel");
    wrap.append(node("h3","Confusion matrix"),node("p","Rows = actual labels · columns = predicted labels. Blue cells are correct predictions.","muted"));
    const matrix=node("div",undefined,"table-wrap matrix");wrap.append(matrix);
    const t=table(matrix,["Actual / predicted",...r.details.labels],r.details.confusion.map((row,i)=>[r.details.labels[i],...row]));
    [...t.tBodies[0].rows].forEach((tr,i)=>tr.cells[i+1].classList.add("hit"));
    visual.append(wrap);
    const report=node("div",undefined,"chart-panel");report.append(node("h3","Per-class performance"));
    const tb=node("div",undefined,"table-wrap");report.append(tb);
    table(tb,["Class","Precision","Recall","F1","Support"],r.details.class_report.map(v=>[v.label,v.precision,v.recall,v.f1,v.support]));
    visual.append(report);
  } else if(r.task==="regression") visual.append(plot(r.details.points,true));
  else {
    const wrap=node("div",undefined,"chart-panel");wrap.append(node("h3","Cluster sizes"));
    const bars=node("div");wrap.append(bars);
    barList(bars,r.details.sizes.map(s=>({feature:"Cluster "+s.cluster,value:s.rows})),Math.max(...r.details.sizes.map(s=>s.rows)));
    visual.append(wrap,plot(r.details.points,false));
    const legend=node("div",undefined,"cluster-legend");
    for(const s of r.details.sizes){const label=node("span","Cluster "+s.cluster);label.style.borderLeft="8px solid "+palette[s.cluster%palette.length];legend.append(label);}
    visual.append(legend);
  }
  $("importance").hidden=!r.importance.length;
  if(r.importance.length)barList($("importance-bars"),r.importance,Math.max(...r.importance.map(f=>f.value),.0001));
}
$("download-model").addEventListener("click",()=>{if(!state.report?.artifact)return;const bytes=Uint8Array.from(atob(state.report.artifact),c=>c.charCodeAt(0));download(new Blob([bytes]),"ml-studio-"+state.report.task+".mlmodel");});
$("download-report").addEventListener("click",()=>{
  if(!state.report)return;
  const {artifact,...report}=state.report;
  download(JSON.stringify({dataset:state.file.name, generated_at:new Date().toISOString(),...report},null,2),"ml-studio-report.json","application/json");
});
$("model-file").addEventListener("change",e=>{
  const file=e.target.files[0];if(!file)return;
  if(!file.name.endsWith(".mlmodel")||file.size>1400000){state.model=null;message("predict-message","Choose a signed .mlmodel file under 1.4 MB.","error");e.target.value="";busy(false);return;}
  state.model=file;$("predictions").hidden=true;state.prediction=null;$("model-info").textContent=file.name+" · Will verify signature during prediction";busy(false);
});
$("predict-file").addEventListener("change",e=>{
  const file=e.target.files[0];if(!file)return;
  if(!file.name.toLowerCase().endsWith(".csv")||file.size>1800000){state.predictionFile=null;message("predict-message","Choose a CSV file under 1.8 MB.","error");e.target.value="";busy(false);return;}
  state.predictionFile=file;$("predictions").hidden=true;state.prediction=null;message("predict-message",file.name+" selected.");busy(false);
});
$("use-training").addEventListener("click",()=>{
  if(!state.file)return;state.predictionFile=state.file;$("predict-file").value="";$("predictions").hidden=true;state.prediction=null;
  message("predict-message","Using "+state.file.name+". Predictions on training data are not an independent evaluation.");busy(false);
});
$("predict").addEventListener("click",async()=>{
  if(state.busy||!state.model||!state.predictionFile)return;
  busy(true);$("predict").textContent="Predicting…";message("predict-message","Validating model and generating predictions…");
  const f=new FormData();f.append("model",state.model);f.append("dataset",state.predictionFile);
  try{
    const p=await api("/api/predict",f);state.prediction=p;
    $("predictions").hidden=false;$("prediction-title").textContent=p.rows+" rows · "+p.column;
    table("pred-table",p.headers,p.preview);message("predict-message","Predictions generated successfully. Download the full result.","success");
  }catch(e){state.prediction=null;$("predictions").hidden=true;message("predict-message",e.message,"error");}
  finally{$("predict").textContent="Generate predictions →";busy(false);}
});
$("download-predictions").addEventListener("click",()=>state.prediction&&download(state.prediction.csv,"ml-studio-predictions.csv"));
document.querySelectorAll(".nav-link").forEach(a=>a.addEventListener("click",()=>{document.querySelectorAll(".nav-link").forEach(n=>n.classList.toggle("active",n===a));}));
fetch("/api/health").then(res=>{if(!res.ok)throw new Error();return res.json();}).then(data=>{
  $("backend").lastChild.textContent=data.model_export?" ML engine online":" Training online · export key required";
}).catch(()=>{$("backend").classList.add("offline");$("backend").lastChild.textContent=" Engine unavailable";});
