"use strict";
const $ = id => document.getElementById(id);
const colors = ["#007466", "#b6482d", "#375bb2", "#cedad7"];
const label = ["Both", "Uniform only", "72/36/20 only", "Neither"];
const hint = "Each square represents a training seed and a shared start.";

function update() {
  const seed = $("seed").value;
  const samples = records[$("split").value].filter(r => seed === "all" || +seed === r[0]);
  const cutoff = +$("limit").value;
  $("cut").textContent = cutoff;
  const totals = [0,0,0], joint = [0,0,0,0];
  const grid = document.createDocumentFragment();
  for (const r of samples) {
    const pass = r.slice(2).map(n => n >= cutoff);
    pass.forEach((yes, k) => totals[k] += Number(yes));
    const outcome = (pass[0] ? 0 : 2) + (pass[2] ? 0 : 1);
    joint[outcome]++;
    const dot = document.createElement("i");
    dot.style.backgroundColor = colors[outcome];
    const detail = "Seed "+r[0]+" · start "+r[1]+" · uniform "+r[2]+" · 72/36/20 "+r[4]+" transfers";
    dot.onpointerenter = () => $("hover").textContent = detail;
    dot.onclick = dot.onpointerenter;
    grid.append(dot);
  }
  $("grid").replaceChildren(grid);
  $("hover").textContent = hint;
  $("grid").onpointerleave = () => $("hover").textContent = hint;
  const bars = ["Uniform","48 / 48 / 32","72 / 36 / 20"];
  $("bars").innerHTML = bars.map((t,k) => {
    const rate=totals[k]*100/samples.length;
    return '<div class="row"><span>'+t+'</span><strong>'+totals[k]+' / '+samples.length+' · '+rate.toFixed(2)+'%</strong></div>'+
      '<div class="track"><div style="background:'+colors[k]+';width:'+rate+'%"></div></div>';
  }).join("");
  $("key").innerHTML = label.map((t,k) => '<span><i style="background:'+colors[k]+'"></i>'+t+' '+joint[k]+'</span>').join("");
  const delta = totals[2]-totals[0];
  $("headline").textContent = "Who reached "+cutoff+(cutoff===1 ? " transfer?" : " transfers?");
  $("counts").textContent = (delta === 0 ? "Uniform and 72/36/20 tied." : "The 72/36/20 group had "+Math.abs(delta)+(delta>0?" more":" fewer")+" qualifying episodes than uniform replay.")+
    " The two outcomes differed on "+(joint[1]+joint[2])+" of "+samples.length+" matched trials.";
  $("sense").textContent = $("split").value === "confirm"
    ? "These fresh starts test the schedules after tuning. Try thresholds 4, 6 and 7 to see how the same groups progress."
    : "The initial test informed the 72/36/20 schedule. Switch to the confirmation set to see how it performed on fresh starts.";
}
for (const k of ["limit","seed","split"]) $(k).oninput = update;
$("reset").onclick = () => {
  $("seed").value = "all";
  $("split").value = "confirm";
  $("limit").value = 6;
  update();
};
update();

// The trace and sampling averages come from CSVs, embedded for offline use.
const stageNames = ["Early · 0–3", "Middle · 4–5", "Late · 6+"];
const actions = records.actions;
const picker = $("action");
picker.max = actions.length;
const lengths = stageNames.map((_, k) => actions.filter(a => a.stage === k).length);
$("strip").innerHTML = lengths.map((n,k) =>
  '<span style="flex:'+n+'">'+["0–3","4–5","6+"][k]+'</span>').join("");
function inspectAction(value) {
  picker.value = Math.max(1,Math.min(actions.length,value));
  const a=actions[Number(picker.value)-1];
  $("at").textContent = a.action+" / "+actions.length;
  $("atTime").textContent = a.end_s.toFixed(3)+" s";
  $("forces").textContent = "Foot loads after this action · left "+a.left_N.toFixed(1)+" N, right "+a.right_N.toFixed(1)+" N";
  $("tag").textContent = stageNames[a.stage]+" transfers";
  $("tag").parentNode.dataset.stage = a.stage;
  $("before").textContent = a.before;
  $("after").textContent = a.after;
  const upcoming=actions[a.action];
  const crossed=upcoming && upcoming.stage !== a.stage;
  const group=["early","middle","late"];
  $("why").textContent = crossed
    ? "This action completes transfer "+a.after+". It stays in the "+group[a.stage]+" group. Action "+(a.action+1)+" starts the "+group[upcoming.stage]+" group."
    : "The robot had completed "+a.before+(a.before===1?" transfer":" transfers")+" before acting. This action belongs to the "+group[a.stage]+" group.";
  $("prev").disabled = a.action === 1;
  $("next").disabled = a.action === actions.length;
}
picker.oninput=()=>inspectAction(+picker.value);
$("prev").onclick=()=>inspectAction(+picker.value-1);
$("next").onclick=()=>inspectAction(+picker.value+1);
function jumpTo(transfer) {
  inspectAction(actions.find(a=>a.after===transfer).action);
}
$("fourth").onclick=()=>jumpTo(4);
$("sixth").onclick=()=>jumpTo(6);
jumpTo(6);

function choosePlan(arm) {
  document.querySelectorAll("#plans button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.arm===arm)));
  const n=records.batches[arm], u=records.batches.uniform;
  $("mix").innerHTML = n.map((value,i) =>
    '<span style="flex:'+value+'" aria-label="'+stageNames[i]+' transfers, '+value.toFixed(2)+' samples">'+
    (arm==="uniform"?value.toFixed(2):value)+'</span>').join("");
  $("mixNote").textContent = arm==="uniform"
    ? "Each stored action has the same chance of being drawn. Only "+(u[2]/1.28).toFixed(2)+"% of samples came after six transfers. Counts vary between batches."
    : "Compared with uniform replay, this batch draws "+(n[2]-u[2]).toFixed(2)+" more late examples and "+(u[0]-n[0]).toFixed(2)+" fewer early ones on average. Late examples take "+(n[2]/1.28).toFixed(3).replace(/0+$/,"").replace(/\.$/,"")+"% of the batch.";
}
document.querySelectorAll("#plans button").forEach(b=>b.onclick=()=>choosePlan(b.dataset.arm));
choosePlan("stage");
