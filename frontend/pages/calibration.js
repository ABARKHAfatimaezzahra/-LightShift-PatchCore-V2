import {heading} from '../js/components.js';
import {disposeDetachedCharts,renderResearchTab} from '../js/b3extended.js';
import {renderHistory,renderStudio} from './calibration_workflows.js';

const tabs=[['studio','Calibration Studio'],['statistical','Statistical Validation'],['sensitivity','Sensitivity Analysis'],['robustness','Robustness & Diagnostics'],['history','Calibration History']];
let lastTab='studio';
export async function render(root,meta,navigate=()=>{}){
 const requested=localStorage.getItem('lightshift-calibration-tab');localStorage.removeItem('lightshift-calibration-tab');
 let active=tabs.some(([id])=>id===requested)?requested:lastTab;
 root.innerHTML=heading('Conformal Calibration','Operational calibration and published B3 research, separated into five focused views.')+`<div class="calibration-tabs" role="tablist" aria-label="Conformal calibration views">${tabs.map(([id,label])=>`<button role="tab" aria-selected="${id===active}" class="calibration-tab ${id===active?'active':''}" data-tab="${id}">${label}</button>`).join('')}</div><div id="calibration-tab-panel" role="tabpanel"></div>`;
 const panel=root.querySelector('#calibration-tab-panel');
 async function show(id){active=id;lastTab=id;root.querySelectorAll('.calibration-tab').forEach(button=>{const selected=button.dataset.tab===id;button.classList.toggle('active',selected);button.setAttribute('aria-selected',String(selected));});panel.innerHTML='<div class="loading"><span class="spinner"></span>Loading view…</div>';disposeDetachedCharts();try{if(id==='studio')await renderStudio(panel,meta);else if(id==='history')await renderHistory(panel,meta);else await renderResearchTab(panel,id,meta,navigate);}catch(error){panel.innerHTML=`<div class="inline-error">${String(error.message||error)}</div>`;}}
 root.querySelectorAll('.calibration-tab').forEach(button=>button.onclick=()=>show(button.dataset.tab));
 await show(active);
}
