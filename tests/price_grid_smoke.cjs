// Static smoke test for the four scale cells, trajectories and forecast combinations.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const base = path.join(__dirname,'..');
const template = fs.readFileSync(path.join(base,'scripts/price_grid_view.html'),'utf8').replaceAll('\r','');
const file = fs.readFileSync(process.argv[2] || path.join(base,'experiment_results/price_grid.html'),'utf8').replaceAll('\r','');
const raw = file.match(/<script type="application\/json" id="evidence">([\s\S]+?)<\/script>/)[1];
assert.ok(file === template.replace('__PRICE_EVIDENCE__',()=>raw),'Regenerate report from current template');
const script = template.match(/<script>([\s\S]+?)<\/script>/)[1];
const nodes = {};
const menus = [];
const tableIds=['levels','changes','waveRows','linkCounts','network','example','prediction','riskCounts','customers','stockPairs','missingPairs','witnessFlow','witnessDays','assemblyTable','oneGood','upLinks','upNext','upWitness','upGaps'];
for(const [,id] of template.split('<script>')[0].matchAll(/\bid="([^"]+)"/g)){
    assert.ok(!nodes[id],id);
    nodes[id] = {value:'',textContent:'',innerHTML:'',addEventListener(){},querySelector(){return {};}};
}
for(const [,id,html] of template.matchAll(/<select id="([^"]+)">([\s\S]*?)<\/select>/g)){
    const options = Array.from(html.matchAll(/<option(?: value="([^"]+)")?>([^<]+)<\/option>/g),
        ([,value,textContent])=>({value:value||textContent,textContent}));
    assert.ok(options.length);
    Object.assign(nodes[id],{value:options[0].value,options});
    Object.defineProperty(nodes[id],'selectedOptions',{get(){return options.filter(o=>o.value===this.value);}});
    menus.push(id);
}
nodes.evidence.textContent=raw;
const document={getElementById:key=>nodes[key]};
const window={innerWidth:1200,addEventListener(){}};
const context=vm.createContext({document,window});
vm.runInContext(script,context,{timeout:5000});
const {show,outcomes,diff,ratio,rate,fmt,grid,seeds,sizes} =
    vm.runInContext("({show,outcomes,diff,ratio,rate,fmt,grid,seeds,sizes})",context);
const result = JSON.parse(fs.readFileSync(path.join(base,'experiment_results/price_grid.json'),'utf8'));
let checks=0;
function check(){
    show();
    for (const id of tableIds){
        const html=nodes[id].innerHTML;
        assert.ok(!/undefined|NaN|Infinity|null/.test(html),id);
        assert.ok(html.includes("<th scope="),id);
        assert.equal((html.match(/<tr>/g)||[]).length,(html.match(/<\/tr>/g)||[]).length,id);
    }
    const plot=nodes.focusPlot.innerHTML;
    assert.ok(!/undefined|NaN|Infinity|null/.test(plot));
    assert.equal((plot.match(/<rect /g)||[]).length,8);
    assert.ok(!/width="-/.test(plot));
    checks++;
}
function series(ids,one){
    if (!ids.length){check();if(one)one();return;}
    const field=nodes[ids[0]];
    const start=field.value;
    for(const choice of field.options){
        field.value=choice.value;
        series(ids.slice(1),one);
    }
    field.value=start;
}
const isRate=k=>/^(missed|deep|tce|spoil|rare_|diverse_)/.test(k);
const near=(x,y)=>assert.ok(Number.isFinite(x) && Math.abs(x-y)<1e-10,String(x)+" vs "+String(y));
series(["metric","window","effect"],()=>{
    const k=nodes.metric.value,p=nodes.window.value,q=nodes.effect.value;
    const f=isRate(k)?100:1;
    for(const s of seeds){
        const row=result.results[s].comparisons.find(v=>v.period===p && v.metric===k && v.effect===q);
        assert.ok(row);
        const vals=outcomes(s);
        ["small30","large30","small100","large100"].forEach((item,i)=>near(vals[i],row[item]*f));
        const interactions=diff(vals);
        ["pop_at_30","pop_at_100","goods_at_3k","goods_at_10k","interaction"].forEach((item,i)=>
            near(interactions[i],row[item]*f));
        for(const [n,m] of sizes){
            for(const r of ["A","P","V"]){
                const key=n+"_"+m+"_"+r;
                near(grid[s][key].summary[p][k],result.results[s].cases[key].summary[p][k]);
            }
        }
    }
});
series(["seedWave"]);
series(["seedLink","job","book","days"],()=>{
    assert.ok(!/undefined|NaN|Infinity|null/.test(nodes.links.innerHTML));
    assert.equal(nodes.linkCounts.innerHTML.includes("Lähtösuhteiden osuus"),nodes.book.value!=="joint");
});
series(["service","group","again"]);
series(["who"],()=>{
    const plot=nodes.inventoryPlot.innerHTML;
    assert.equal((plot.match(/<polyline /g)||[]).length,2);
    assert.ok(!/undefined|NaN|Infinity|null/.test(plot));
    const days=nodes.witnessDays.innerHTML;
    assert.equal((days.match(/<tr>/g)||[]).length,51);
    assert.ok(days.includes(">501<") && days.includes(">550<"));
    const expected=JSON.parse(raw).extensions["2129V"].stock.flatMap(
        x=>x.example[nodes.who.value].days.filter(t=>t.incoming>0).map(t=>t.cycle));
    const actual=Array.from(plot.matchAll(/<title>(\d+) · saanto/g),m=>Number(m[1]));
    assert.deepEqual(actual,expected);
    if(nodes.who.value==="6423")assert.equal(expected[0],532);
    window.innerWidth=372;
    show();
    assert.ok(nodes.inventoryPlot.innerHTML.includes("0 0 355 236"));
    window.innerWidth=1200;
});
const evidence=JSON.parse(raw);
series(["goods","sample","event","alert","sampleTime"],()=>{
    for(const s of seeds){
        const id=nodes.goods.value+"."+s,mode=nodes.sampleTime.value;
        const z=mode==="earlier"?evidence.risk[id]:evidence.heldout.data[id][mode];
        const e=z[nodes.sample.value][nodes.event.value];
        const row=e.alternatives[nodes.alert.value];
        assert.ok(nodes.riskCounts.innerHTML.includes(">"+fmt(row.warned,0)+"<"));
        assert.ok(nodes.prediction.innerHTML.includes(">"+fmt(e.brier[nodes.alert.value],7)+"<"));
        assert.ok(nodes.prediction.innerHTML.includes(">"+fmt(e.changes[nodes.alert.value]*1e5,2)+"<"));
    }
});
series(["function","basis","gate"],()=>{
    assert.equal((nodes.assemblyTable.innerHTML.match(/<tr>/g)||[]).length,9);
});
series(["function","product"],()=>{
    assert.equal((nodes.oneGood.innerHTML.match(/<tr>/g)||[]).length,5);
    for(const s of seeds){
        for(const m of [30,100]){
            const g=nodes.product.value,k=nodes.function.value;
            const x=evidence.source[m+"_"+s][g][k].joint["3"];
            const row=[x.origin,x.continued].map(v=>"<td>"+fmt(v,0)+"</td>").join("");
            assert.ok(nodes.oneGood.innerHTML.includes(s+" · "+m+" / g"+g+"</th>"+row));
        }
    }
});
series(["cluster","scheme","supplierSeed"],()=>{
    const choice=nodes.cluster.value, method=nodes.scheme.value,seed=nodes.supplierSeed.value;
    const plot=nodes.transition.innerHTML;
    assert.ok(!/undefined|NaN|Infinity|width="-|null/.test(plot));
    const sizes=Number(choice)>=30 || choice==="extra"?[100]:[30,100];
    assert.equal((plot.match(/<h3>/g)||[]).length,sizes.length);
    assert.equal((nodes.upLinks.innerHTML.match(/<tr>/g)||[]).length,sizes.length+1);
    for(const n of sizes){
        const arr=[];
        for(const s of seed==="pooled"?seeds:[seed]){
            const rows=evidence.upstream[n+"_"+s].series[method];
            const [a,b]=({first4:[0,4],next26:[4,30],shared:[0,30],extra:[30,100],
                all:[0,n]})[choice]??[Number(choice),Number(choice)+1];
            arr.push(...rows.slice(a,b));
        }
        const total=k=>arr.reduce((t,y)=>t+y[k],0);
        const row=(id,fields)=>{
            const html=fields.map(v=>"<td>"+(typeof v==="string"?v:fmt(v,0))+"</td>").join("");
            assert.ok(nodes[id].innerHTML.includes(n+" lajia</th>"+html+"</tr>"),id+"/"+choice);
        };
        assert.ok(plot.includes(n+" lajia · "+fmt(total("initial_regular"),0)+" / "+fmt(total("people"),0)));
        row("upGaps",["stopped_regular","inbound_missing","outbound_missing","both_missing",
            "both_weak","no_days"].map(total));
        row("upLinks",[total("links"),total("kept"),rate(ratio(total("kept"),total("links"))),
            total("lost"),total("new_links"),total("later_links")]);
        row("upNext",["lost","both_switched","only_maker","only_intermediary","neither"].map(total));
        row("upWitness",[total("lost"),total("listed"),total("lost")-total("trade_gap"),
            total("listed_and_traded"),total("same_product"),total("shorter"),total("absent")]);
    }
});
assert.equal(ratio(0,0),null);
assert.notEqual(rate(0),rate(null));
assert.throws(()=>fmt(NaN));
assert.ok(nodes.verified.textContent.includes("24 taloutta"));
assert.ok(nodes.example.innerHTML.includes("526–550"));
assert.equal(menus.length,24);
assert.equal(checks,2236);
console.log(checks,"selections: effects, roles, terms and missing denominators OK");
