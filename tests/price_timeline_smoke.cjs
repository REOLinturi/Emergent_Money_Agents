// Run the embedded timeline against its exact signed inputs, including partial last blocks.
'use strict';
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const assert=require("node:assert/strict"),crypto=require("node:crypto");
const base=path.join(__dirname,".."),results=path.join(base,"experiment_results");
const n=Number(process.argv[2] || 250);
const file=path.join(results,"price_timeline_"+n+".html");
const hash=file=>crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const html=fs.readFileSync(file,"utf8");
const raw=html.match(/<script type="application\/json" id="historyRows">([\s\S]+?)<\/script>/)[1];
const tpl=path.join(base,"scripts","price_timeline.html");
assert.ok(html===fs.readFileSync(tpl,"utf8").replaceAll("\r","").replace("__PRICE_EVIDENCE__",()=>raw));
const d=JSON.parse(raw);
assert.equal(n,d.last);
const proof=JSON.parse(fs.readFileSync(path.join(results,d.proof),"utf8"));
assert.equal(hash(file),proof.page_hash);
assert.equal(hash(tpl),proof.inputs["price_timeline.html"]);
assert.equal(hash(path.join(results,d.csv)),proof.table_hash);
assert.equal(fs.readFileSync(path.join(results,d.csv),"utf8").trim().split("\n").length,n+1);
const program=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes={};
for(const [,id] of html.split("<script>")[0].matchAll(/\bid="([^"]+)"/g)){
    assert.ok(!nodes[id],id);
    nodes[id]={innerHTML:"",value:"",textContent:"",events:{},setAttribute(k,x){this[k]=x;},
               addEventListener(k,f){this.events[k]=f;},querySelector(){return this;},
               getBoundingClientRect(){return {width:1100,left:0};}};
}
for(const [,id,source] of html.matchAll(/<select id="([^"]+)">([\s\S]*?)<\/select>/g)){
    const opts=Array.from(source.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),m=>m[1]||m[2]);
    assert.ok(opts.length);
    Object.assign(nodes[id],{value:opts[0],opts});
}
nodes.historyRows.textContent=raw;
const window={innerWidth:1280,addEventListener(k,f){this[k]=f;}};
const document={getElementById:k=>nodes[k]};
const context=vm.createContext({document,window});
vm.runInContext(program,context,{timeout:5000});
const {intervals,plot,choose,losses}=context;
const expected=(rows,f)=>rows.reduce((a,r)=>a+Number(r[d.fields.indexOf(f)]),0);
const near=(x,y)=>assert.ok(Number.isFinite(x) && Math.abs(x-y)<1.e-7*Math.max(1,Math.abs(y)));
let runs=0;
function cycle(ids,check){
    if(ids.length===0){check();runs++;return;}
    const field=nodes[ids[0]];
    const start=field.value;
    for(const k of field.opts){field.value=k;cycle(ids.slice(1),check);}
    field.value=start;
}
function noBadHTML(){
    for(const [id,node]of Object.entries(nodes)){
        if(id!=="historyRows")assert.ok(!/undefined|NaN|Infinity|null/.test(node.innerHTML+node.textContent),id);
    }
}
for(const size of [360,1280]){
    window.innerWidth=size;
    window.resize();
    cycle(["view","phase","width"],()=>{
        const view=nodes.view.value,phase=+nodes.phase.value,w=+nodes.width.value;
        plot();
        const blocks=intervals(phase,w,view);
        const first=phase<0?n+phase:phase;
        assert.equal(blocks.length,Math.ceil((n-first)/w));
        assert.equal(nodes.cursor.max,String(blocks.length-1));
        assert.equal(blocks[0].a,first+1);assert.equal(blocks.at(-1).b,n);
        assert.equal(nodes.next.disabled,true);
        choose(-1);assert.equal(nodes.prev.disabled,true);
        assert.equal(nodes.cursor.value,"0");
        assert.ok(nodes.trace.innerHTML.includes(size===360?"0 0 360 236":"0 0 1100 296"));
        assert.ok(nodes.phaseSummary.innerHTML.includes("<th"));
        if(blocks.length===1)assert.ok(nodes.trace.innerHTML.includes("<circle"));
        else assert.ok(nodes.trace.innerHTML.includes("<polyline"));
        if(view==="speed" || view==="friction" || view==="tries"){
            for(const b of blocks){
                const sub=d.values.slice(b.a-1,b.b);
                if(view==="speed")near(b.values[0],expected(sub,"total")/sub.length);
                if(view==="friction")near(b.values[0],100*expected(sub,"tce_cost_in_time_total")/expected(sub,"production_time_value"));
                if(view==="tries")near(b.values[2],.001*(expected(sub,"proposed")-expected(sub,"trades"))/sub.length);
            }
        }
        noBadHTML();
    });
}
cycle(["signal","cut"],()=>{
    losses();noBadHTML();
    const counts=d.economy.series[nodes.signal.value].counts[nodes.cut.value];
    assert.equal((nodes.eventList.innerHTML.match(/<tr>/g)||[]).length,counts.count+1);
    assert.equal((nodes.sensitivity.innerHTML.match(/<tr>/g)||[]).length,4);
});
plot();
nodes.trace.events.pointerdown({clientX:0});
assert.equal(nodes.cursor.value,"0");
nodes.trace.events.pointermove({clientX:1100,pointerType:"mouse"});
assert.equal(nodes.cursor.value,nodes.cursor.max);
nodes.prev.events.click();assert.equal(nodes.cursor.value,String(Number(nodes.cursor.max)-1));
nodes.next.events.click();assert.equal(nodes.cursor.value,nodes.cursor.max);
assert.equal(runs,333);
console.log("Timeline",n,"passed",runs,"combinations with correct data, hashes and navigation");
