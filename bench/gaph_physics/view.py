"""Build an offline, dependency-free side-by-side study viewer from the primary and directional studies."""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {
    "native": "原生测量",
    "fast": "Fast",
    "fast_agp": "Fast + AGP",
    "refined": "单轴修正",
    "dual": "双轴修正",
}
COLORS = ["#3355a0", "#b64d13", "#7d46ad", "#007869", "#b62350"]
TABLE_MM = 765  # hexashell.world.TABLE_Z


def compact(row):
    o = row["opts"]
    base = TABLE_MM + o["size"][2] * 500
    xy = [round(x * 1000, 3) for x in o["xy"]]
    path = [[0, *xy, 0, None, None, None, 0]]
    for h in row["history"]:
        x, y, z = h["xyz"]
        a, b, c = h["tcp"]
        path.append(
            [
                h["step"],
                *[
                    round(v, 3)
                    for v in (
                        x * 1000,
                        y * 1000,
                        z * 1000 - base,
                        a * 1000,
                        b * 1000,
                        c * 1000 - base,
                    )
                ],
                len(h["pads"]),
            ]
        )
    assert abs(max(h[3] for h in path) - row["peak_mm"]) < 0.01
    assert all(h[0] == i for i, h in enumerate(path))
    history = row["history"]
    assert row["task"] == "transfer" and row["steps"] == len(history)

    def offset(h):
        return 1000 * math.dist(h["xyz"][:2], (0.18, -0.08))

    assert abs(offset(history[-1]) - row["final_mm"]) <= 0.00501
    n = row["phases"].get("pickup", 0)
    lifted = n >= 3 and all(
        len(h["pads"]) == 2 and h["xyz"][2] * 1000 - base >= 75
        for h in history[n - 3 : n]
    )
    assert lifted == row["lifted"]
    assert row["success"] == (
        lifted
        and not row["errors"]
        and all(
            not h["pads"]
            and h["up"] > 0.98
            and abs(h["xyz"][2] * 1000 - base) < 2
            and h["speed"] < 0.01
            and offset(h) < 10
            and h["tcp"][2] * 1000 > base + 70
            for h in history[-3:]
        )
    )
    return {
        "m": row["mode"],
        "l": row["layout"],
        "b": row["bias"],
        "o": o,
        "p": path,
        "peak": row["peak_mm"],
        "end": row["final_mm"],
        "ok": row["success"],
        "up": row["lifted"],
        "error": row["errors"][0][0] if row["errors"] else "",
        "pickup": row["phases"].get("pickup"),
    }


def build():
    data = json.loads((HERE / "study.json").read_text())
    raw = data["rows"]
    for name in ("transverse.json", "dual.json"):
        path = HERE / name
        if path.exists():
            for row in json.loads(path.read_text()):
                raw.append(row)
                if "single" in row:
                    single = row["single"]
                    assert single["mode"] == "refined"
                    assert (single["bias"], single["direction_deg"]) == (
                        row["bias"],
                        row["direction_deg"],
                    )
                    raw.append({**single, "layout": row["layout"]})
    directions = {
        0: "闭合方向 · 0°",
        90: "正交方向 · 90°",
        45: "斜向 · 45°",
        135: "斜向 · 135°",
    }
    cases = []
    for d, label in directions.items():
        group = [r for r in raw if r.get("direction_deg", 0) == d]
        if group:
            cases.append({**dataset(group), "direction": d, "label": label})
    assert sum(len(c["rows"]) for c in cases) == len(raw)
    payload = {"cases": cases, "colors": COLORS, "names": NAMES}
    packed = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (HERE / "view.html").write_text(HTML.replace("__DATA__", packed), encoding="utf-8")


def dataset(raw):
    rows = [compact(r) for r in raw]
    layouts = sorted({r["l"] for r in rows})
    biases = sorted({r["b"] for r in rows})
    modes = [m for m in NAMES if any(r["m"] == m for r in rows)]
    keys = {(r["l"], r["b"], r["m"]) for r in rows}
    assert len(keys) == len(rows) == len(layouts) * len(biases) * len(modes)
    for l in layouts:
        for b in biases:
            group = [r for r in raw if r["layout"] == l and r["bias"] == b]
            assert len({(r["rgb"], tuple(r["observed"])) for r in group}) == 1
            assert all(r["opts"] == group[0]["opts"] for r in group)
    return {"rows": rows, "layouts": layouts, "biases": biases, "modes": modes}


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HexaShell · 物体搬运轨迹</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f9;color:#142231;font:14px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1220px;margin:auto;padding:32px 30px}h1,h2,p{margin:0}h1{letter-spacing:-.03em;font-size:clamp(25px,3vw,34px);margin:4px 0}h2{font-size:17px}p,.muted{color:#536475}header small{color:#006e61;letter-spacing:.12em;font-weight:750}.panel{background:white;border:1px solid #dce2e8;border-radius:14px;margin-top:16px;overflow:hidden}
#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:20px 0}
.card{display:block;text-align:left;padding:13px 18px;background:white;border-radius:12px;border:1px solid #dce2e8}
.card b{display:block;font-size:26px;font-weight:650}.card small{font-size:13px;color:#586679;font-weight:400}
button,select{font:inherit;color:inherit;background:white;padding:6px 13px;cursor:pointer;border:1px solid #ccd6dc;border-radius:8px}
button:hover,select:hover{border-color:#007869}button[aria-pressed=true]{background:#e1f2ee;border-color:#007869;color:#005b50}
.tools,.row{display:flex;align-items:center;flex-wrap:wrap;gap:10px 18px}.tools{padding:15px 20px 8px}.row{justify-content:space-between}.tools label{display:flex;align-items:center;gap:7px}
#bias{display:flex;gap:4px;flex-wrap:wrap}input{accent-color:#007869}.details{padding:0 20px 12px;color:#536475;font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;border-block:1px solid #e1e6eb}
figure{margin:0;padding:15px 18px 3px;min-width:0}figure+figure{border-left:1px solid #e1e6eb}svg{display:block;width:100%}svg text{font:12px system-ui;fill:#596a7a}
.track{display:flex;gap:20px;align-items:center;padding:10px 20px}#step{flex:1;min-width:20px}output{min-width:104px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right}td,th{padding:9px 18px;border-top:1px solid #e7ebef}th{background:#f8fafb;font-weight:550;color:#526273;font-size:13px}td:first-child,th:first-child{text-align:left}.ok,.bad{font-weight:650;color:#007565}.bad{color:#a2430d}.label{font-weight:650;display:inline-flex;align-items:center;gap:8px}.label i{height:4px;width:22px;border-radius:2px}
section h2{padding:15px 18px 10px}footer{margin:20px 3px;font-size:13px}footer p{margin:6px 0}footer b{color:#213241}#summary{font-size:14px}
@media(max-width:730px){main{padding:18px 10px}.grid{grid-template-columns:1fr}figure+figure{border:0;border-top:1px solid #e1e6eb}#cards{grid-template-columns:1fr 1fr;gap:6px}.card{padding:10px}td,th{padding:8px 11px}.tools{padding:12px}.card b{font-size:22px}button{padding:5px 10px}}
</style>
<main><header><small>HEXASHELL　/　GAPH　·　MUJOCO</small><h1>抓起之后，物体落在哪里？</h1><p id="summary"></p></header>
<div class="tools" style="padding-left:0" id="direction"></div><p id="subset"></p><div id="cards"></div>
<div class="panel">
<div class="tools"><label>布局 <select id="layout"></select></label><div class="row">注入偏差（mm）<div id="bias"></div></div><label><input id="tcp" type="checkbox">叠加夹爪中心</label></div>
<div class="details" id="desc"></div>
<div class="grid">
<figure><div class="row"><h2>物体抬升高度</h2><span class="muted">相对初始中心 · mm</span></div><svg id="height" viewBox="0 0 510 320" aria-label="各策略的抬升高度随仿真步数变化"></svg></figure>
<figure><div class="row"><h2>俯视轨迹</h2><span class="muted">世界 X、Y · mm</span></div><svg id="xy" viewBox="0 0 510 320" aria-label="各策略物体俯视路径及目标区域"></svg></figure>
</div>
<div class="track"><output id="current"></output><input type="range" min="0" id="step" aria-label="查看仿真步数"><button id="last">末步</button></div>
<div class="scroll"><table><thead><tr><th>策略</th><th>当前高度 mm</th><th>当前接触指数量</th><th>峰值 mm</th><th>最终水平误差 mm</th><th>整局结果</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="details" style="padding-top:10px">点按上方策略卡可突出单条轨迹，再按一次显示全部。圆点标记所选步，细虚线为可选的夹爪中心。重合的线条会互相遮挡。提前结束的轨迹不补帧。</p></div>
<section class="panel"><h2>各偏差下完成搬运的布局数</h2><div class="scroll"><table id="matrix"></table></div></section>
<section class="panel" id="paired"><h2>单轴与双轴的配对结果</h2><div class="scroll"><table id="compare"></table></div></section>
<footer><p><b>实验设计　</b>固定脚本在同一初始画面和同一测量条件下执行。以估计夹持轴为 0°，旋转所选角度后按有符号偏差移动测量中心，图像轮廓保持不变。135° 组的偏差为 −18 mm，等效于沿 −45° 偏移 18 mm。原生方案使用测量中心，Fast 使用快速抓姿，Fast + AGP 按截面和余量尝试重新居中。<span id="refine"></span></p>
<p><b>评分依据　</b>取物体真实仿真中心。抬升阶段最后 3 步均需上升至少 75 mm 且两指均接触。搬运还要求无脚本报错，最后 3 步均与手指脱离，物体向上轴的竖直分量大于 0.98，高度差小于 2 mm，速度低于 10 mm/s，水平误差小于 10 mm，夹爪中心高于物体初始中心 70 mm 以上。</p>
<p><b>适用范围　</b>合成画面按颜色提取轮廓。MuJoCo 模拟受力手指与单个自由刚体，腕部按预设轨迹运动，每个动作步含 40 个 1 ms 物理子步。结果只覆盖这些固定布局与人工偏差，未评测自主模型、完整机械臂动力学或真机。摩擦控制组未计入汇总。</p></footer>
</main>
<script>
const {cases,colors,names}=__DATA__;
const $=id=>document.getElementById(id), fmt=b=>b>0?'+'+b:String(b), count=(a,k)=>a.filter(r=>r[k]).length;
const col=m=>colors[Object.keys(names).indexOf(m)], key=m=>'<span class="label"><i style="background:'+col(m)+'"></i>'+names[m]+'</span>';
let bias=-12,selected='',group=[],maxStep,rows,layouts,biases,modes;
$('summary').textContent=cases.length+' 个偏差方向，共 '+cases.reduce((v,c)=>v+c.rows.length,0)+' 次仿真。各方向的试验条件不同，请在同一方向、布局和偏差下比较策略。';
$('direction').innerHTML=cases.map((c,i)=>'<button data-dir="'+i+'">'+c.label+'</button>').join('');
for(const b of document.querySelectorAll('[data-dir]'))b.onclick=()=>setDirection(+b.dataset.dir);
if(cases.some(c=>c.modes.includes('refined'))) $('refine').textContent='单轴修正使用 refine_grasp 估计闭合轴上的调整量。双轴修正额外启用 center_along，沿正交轴重新居中。';
const paired=cases.filter(c=>c.modes.includes('dual')&&c.modes.includes('refined'));
$('paired').hidden=!paired.length;
$('compare').innerHTML='<tr><th>方向</th><th>单轴成功</th><th>双轴成功</th><th>仅双轴成功</th><th>仅单轴成功</th></tr>'+paired.map(c=>{
const a=c.rows.filter(r=>r.m==='refined'), b=a.map(r=>c.rows.find(s=>s.m==='dual'&&s.l===r.l&&s.b===r.b));
return '<tr><td>'+c.label+'</td><td>'+count(a,'ok')+' / '+a.length+'</td><td>'+count(b,'ok')+' / '+b.length+'</td><td>'+b.filter((r,i)=>r.ok&&!a[i].ok).length+'</td><td>'+a.filter((r,i)=>r.ok&&!b[i].ok).length+'</td></tr>';
}).join('');
function setDirection(i){
({rows,layouts,biases,modes}=cases[i]);
const known=$('layout').value;
selected='';
if(!biases.includes(bias))bias=biases[0];
for(const b of document.querySelectorAll('[data-dir]'))b.setAttribute('aria-pressed',+b.dataset.dir===i);
$('subset').textContent=cases[i].label+'　｜　'+layouts.length+' 个布局 × '+biases.length+' 档偏差 × '+modes.length+' 种策略，共 '+rows.length+' 次仿真。卡片汇总该方向全部条件。';
$('cards').innerHTML=modes.map(m=>{let a=rows.filter(r=>r.m===m);return '<button aria-pressed="false" class="card" data-mode="'+m+'">'+key(m)+'<b>'+count(a,'ok')+' / '+a.length+' <small>搬运成功</small></b><small>抬升成功 '+count(a,'up')+' / '+a.length+'</small></button>'}).join('');
$('matrix').innerHTML='<tr><th>策略</th>'+biases.map(b=>'<th>'+fmt(b)+' mm</th>').join('')+'</tr>'+modes.map(m=>'<tr><td>'+key(m)+'</td>'+biases.map(b=>{let a=rows.filter(r=>r.m===m&&r.b===b);return '<td>'+count(a,'ok')+' / '+a.length+'</td>'}).join('')+'</tr>').join('');
$('layout').innerHTML=layouts.map(l=>'<option value="'+l+'">'+String(l).padStart(2,'0')+'</option>').join('');
$('layout').value=known&&layouts.includes(+known)?known:(layouts.includes(2)?2:layouts[0]);
$('bias').innerHTML=biases.map(b=>'<button data-bias="'+b+'">'+fmt(b)+'</button>').join('');
for(const b of document.querySelectorAll('[data-bias]')) b.onclick=()=>{bias=+b.dataset.bias;update()};
for(const b of document.querySelectorAll('[data-mode]')) b.onclick=()=>{selected=selected===b.dataset.mode?'':b.dataset.mode;render()};
update();
}
const text=(x,y,t,a='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+t+'</text>';
const line=(x,y,u,v,c='#e2e8ee',dash='')=>'<path d="M'+x+','+y+'L'+u+','+v+'" stroke="'+c+'" stroke-dasharray="'+dash+'"/>';
const dot=(x,y,c,r=4)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="white" stroke-width="1.2"/>';
function draw(side,step){
 let top=side==='xy', hand=$('tcp').checked, all=group.flatMap(r=>r.p),xs=[180],ys=[-80];
 for(let h of all){xs.push(h[1]);ys.push(h[2]);if(hand&&h[0]){xs.push(h[4]);ys.push(h[5])}}
 let x0=0,x1=maxStep,y0=-10,y1=Math.ceil((Math.max(105,...all.map(h=>Math.max(h[3],hand?h[6]:0)))+5)/25)*25;
 if(top){
 let midX=(Math.min(...xs)+Math.max(...xs))/2,midY=(Math.min(...ys)+Math.max(...ys))/2;
 let sy=Math.max(80,Math.max(...ys)-Math.min(...ys)+40,(Math.max(...xs)-Math.min(...xs)+40)*250/430);
 x0=midX-sy*430/500;x1=2*midX-x0;y0=midY-sy/2;y1=2*midY-y0;
 }
 const X=v=>52+(v-x0)*430/(x1-x0),Y=v=>278-(v-y0)*250/(y1-y0);
 let s='', dx=top?(x1-x0>220?50:25):10,dy=top?dx:(y1>200?50:25);
 for(let v=Math.ceil(x0/dx)*dx;v<=x1;v+=dx)s+=line(X(v),28,X(v),278)+text(X(v),297,v);
 for(let v=Math.ceil(y0/dy)*dy;v<=y1;v+=dy)s+=line(52,Y(v),482,Y(v))+text(43,Y(v)+4,v,'end');
 if(top){
 s+='<circle cx="'+X(180)+'" cy="'+Y(-80)+'" r="'+(X(190)-X(180))+'" fill="#d6f2e8" stroke="#43896c" stroke-dasharray="4 3"/>';
 s+=line(X(180)-5,Y(-80),X(180)+5,Y(-80),'#215441')+line(X(180),Y(-80)-5,X(180),Y(-80)+5,'#215441');
 s+=text(52,16,'绿色区域为目标半径 10 mm','start')+text(490,297,'X','start')+text(40,20,'Y');
 }else{
 s+=line(52,Y(75),482,Y(75),'#7f8d99','5 4')+text(54,16,'抬升阈值 75 mm','start')+text(482,315,'动作步','end')+line(X(step),28,X(step),278,'#465c6e','3 3');
 }
 const order=group.slice().sort((a,b)=>Number(a.m===selected)-Number(b.m===selected));
 for(const r of order){
 s+='<g opacity="'+(!selected||selected===r.m?1:.13)+'">';
 for(let k of hand?[3,0]:[0]){
 let pts=r.p.filter(h=>!k||h[0]),coord=h=>[X(top?h[k+1]:h[0]),Y(top?h[k+2]:h[k+3])];
 s+='<polyline points="'+pts.map(h=>coord(h).join(',')).join(' ')+'" stroke="'+col(r.m)+'" stroke-width="'+(k?1.2:2.5)+'" stroke-dasharray="'+(k?'4 4':'none')+'" fill="none" stroke-linejoin="round"/>';
 if(r.p[step]&&(!k||step))s+=dot(...coord(r.p[step]),col(r.m),k?2.8:4.4);
 }
 s+='</g>';
 }
 $(side).innerHTML=s;
}
function render(){
 let n=+$('step').value;$('current').textContent='第 '+n+' / '+maxStep+' 步';
 for(const b of document.querySelectorAll('[data-mode]'))b.setAttribute('aria-pressed',b.dataset.mode===selected);
 draw('height',n);draw('xy',n);
 $('rows').innerHTML=group.map(r=>{let h=r.p[n],result=r.ok?'搬运成功':r.error?'执行中断':r.up?'仅抬升成功':'抬升失败';
 return '<tr><td>'+key(r.m)+'</td><td>'+(h?h[3].toFixed(2):'已结束')+'</td><td>'+(h?h[7]:'—')+'</td><td>'+r.peak.toFixed(2)+'</td><td>'+r.end.toFixed(2)+'</td><td class="'+(r.ok?'ok':'bad')+'">'+result+'</td></tr>'}).join('');
}
function update(){
 group=modes.map(m=>rows.find(r=>r.m===m&&r.l===+$('layout').value&&r.b===bias));
 maxStep=Math.max(...group.map(r=>r.p.length-1));$('step').max=maxStep;$('step').value=maxStep;
 for(const b of document.querySelectorAll('[data-bias]'))b.setAttribute('aria-pressed',+b.dataset.bias===bias);
 let o=group[0].o;$('desc').textContent='物体尺寸 '+o.size.map(v=>Math.round(1000*v)).join(' × ')+' mm　·　朝向 '+o.yaw+'°　·　质量 '+Math.round(1000*o.mass)+' g　·　指面摩擦系数 '+o.friction;
 render();
}
$('step').oninput=render;$('layout').onchange=update;$('tcp').onchange=render;$('last').onclick=()=>{$('step').value=maxStep;render()};
setDirection(0);
</script></html>"""

if __name__ == "__main__":
    build()
