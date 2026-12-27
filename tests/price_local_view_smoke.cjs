// Offline view: run the chart, event selectors, buttons and all four catalogues.
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path"),assert=require("node:assert/strict");
const crypto=require("node:crypto");
const base=path.join(__dirname,".."),results=path.join(base,"experiment_results");
const read=p=>fs.readFileSync(p,"utf8");
const sum=p=>crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
const template=path.join(base,"scripts","price_local_view.html"),tpl=read(template).replaceAll("\r","");
const synthetic=process.argv.includes("--fixture");
const htmlFile=path.join(results,"price_local_view.html");
let html=synthetic?tpl:read(htmlFile);
const nodes={mark:{}};
const doc={getElementById(id){assert.ok(nodes[id],id);return nodes[id];}};
const win={addEventListener(k,f){this[k]=f;}};
let width=1100;
for(const [,id] of html.split("<script>")[0].matchAll(/\bid="([^"]+)"/g)){
    assert.ok(!nodes[id],id);
    nodes[id]={innerHTML:"",value:"",textContent:"",events:{},setAttribute(k,x){this[k]=x;},
               addEventListener(k,f){this.events[k]=f;},focus(){},scrollIntoView(){},
               getBoundingClientRect(){return {width,left:5};}};
}
nodes.mark.setAttribute=function(k,x){this[k]=x;};
for(const [,id,source] of html.matchAll(/<select id="([^"]+)">([\s\S]*?)<\/select>/g)){
    const opts=Array.from(source.matchAll(/<option value="([^"]+)">/g),m=>m[1]);
    if(opts.length)Object.assign(nodes[id],{value:opts[0],opts});
}
assert.equal(nodes.metric.opts.length,15);
function fixture(){
    const blocks=Array.from({length:290},(_,i)=>{
        const bands={};
        for(const [k,p] of [["rare",.2],["common",.8],["first4",.1],["g0",.005]]){
            const shares={},totals={};
            for(const f of nodes.metric.opts){
                shares[f]=p*(i%2?.9:1);totals[f]=10*p*(i%2?1.2:.95);
            }
            bands[k]={shares,totals,rates:{both:.1,spend_prior:.8,spend_low:.2,spend_high:.4,friction:.2}};
        }
        return {last:110+i*10,bands,ls:20+i/10,gini:.321,top:15,top_share:.2};
    });
    const events=Array.from({length:16},(_,i)=>[110+20*i,120+20*i,130+20*i]);
    return {blocks,events,effects:events.map(()=>({rare:[.01,.01,.01,.01],common:[-.01,-.01,-.01,-.01],old:.2,new:.2})),rates:Object.fromEntries(["retail","buffer-hold","stocked-hold"].map(k=>[k,{buffer:6,combo:5}])),
            counts:{settled:12345}};
}
let raw;
if(synthetic){
    raw=JSON.stringify(fixture());
}else{
    raw=html.match(/<script type="application\/json" id="payRows">([\s\S]*?)<\/script>/)[1];
    assert.ok(html===tpl.replace("__PRICE_EVIDENCE__",()=>raw));
    const meta=JSON.parse(read(path.join(results,"price_local_view.json")));
    assert.equal(sum(htmlFile),meta.page);assert.equal(sum(template),meta.template);
    for(const [f,h] of Object.entries(meta.tables))assert.equal(sum(path.join(results,f)),h);
    assert.equal(meta.source,sum(path.join(results,"price_local_money.json")));
    assert.equal(meta.events,sum(path.join(results,"price_local_cycles.json")));
    assert.equal(meta.speed,sum(path.join(results,"price_search_continuity_timed.json")));
    assert.equal(meta.attribution,sum(path.join(results,"price_payment_factors.json")));
    for(const [,file] of html.matchAll(/href="([^"#]+)"/g))assert.ok(fs.existsSync(path.join(results,file)),file);
}
nodes.payRows.textContent=raw;
const d=JSON.parse(raw);
assert.equal(d.events.length,16);assert.equal(d.blocks.length,290);
const program=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const scope=vm.createContext({document:doc,window:win});
vm.runInContext(program,scope,{timeout:5000});
const reject=()=>{ for(const k of ["hint","stats","summary","reading","detail","changes","trace","times","effectNote","effects"]){
    const text=nodes[k].innerHTML+nodes[k].textContent;
    assert.ok(text.length>0&&!/NaN|undefined|Infinity|\[object|__PRICE_/.test(text),k);
}};
let n=0;
for(const b of nodes.band.opts)for(const m of nodes.metric.opts){
    nodes.band.value=b;nodes.metric.value=m;
    nodes.metric.events.change();
    const counts=scope.profile();
    const pts=d.events.map(pair=>pair.map(end=>d.blocks[end/10-11].bands[b]));
    const more=pts.filter(([a,z])=>z.shares[m]>a.shares[m]);
    assert.equal(counts.up,more.length);
    assert.equal(counts.increase,pts.filter(([a,z])=>z.totals[m]>a.totals[m]).length);
    assert.equal(counts.other,more.filter(([a,z])=>z.totals[m]<=a.totals[m]).length);
    for(const v of nodes.span.opts){
        width=v==="full"?1112:317;
        nodes.span.value=v;
        nodes.span.events.change();
        for(const i of [0,7,15]){
            nodes.event.value=String(i);
            nodes.event.events.change();
            const j=d.events[i][1]/10-11;
            assert.equal(nodes.cursor.value,String(j));
            assert.equal(scope.values(d.events[i][1]).total,pts[i][1].totals[m]);
            assert.equal(scope.values(d.events[i][1]).ratio,pts[i][1].shares[m]);
            assert.equal((nodes.trace.innerHTML.match(/<polyline/g)||[]).length,3);
            nodes.trace.events.pointerdown({clientX:5});assert.equal(nodes.cursor.value,nodes.cursor.min);
            nodes.trace.events.pointermove({clientX:width+5,pointerType:"mouse"});
            assert.equal(nodes.cursor.value,nodes.cursor.max);
            reject();n++;
        }
    }
}
nodes.changes.events.click({target:{dataset:{choice:"4"}}});
assert.equal(nodes.event.value,"4");
nodes.earlier.events.click();assert.equal(nodes.event.value,"3");
nodes.later.events.click();assert.equal(nodes.event.value,"4");
nodes.prev.events.click();nodes.next.events.click();
win.resize();reject();
console.log(synthetic?"Synthetic":"Verified",n,"payment views, controls, periods and scores");
