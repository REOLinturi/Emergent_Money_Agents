// Static smoke test for both seeds, catalogues, ledgers and every named control.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const base = path.join(__dirname,'..');
const template = fs.readFileSync(path.join(base,'scripts/price_ladder_view.html'),'utf8').replaceAll('\r','');
const file = fs.readFileSync(process.argv[2] || path.join(base,'experiment_results/price_ladder.html'),'utf8').replaceAll('\r','');
const raw = file.match(/<script type="application\/json" id="evidence">([\s\S]+?)<\/script>/)[1];
assert.ok(file === template.replace('__PRICE_EVIDENCE__',()=>raw),'Regenerate report from current template');
const script = template.match(/<script>([\s\S]+?)<\/script>/)[1];
const nodes = {};
const menus = [];
const tableIds=['macro','levels','cohorts','grid','budget','later','route','money'];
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
const {show,active,at,exportRows,evidence,pct,fmt} =
    vm.runInContext("({show,active,at,exportRows,evidence,pct,fmt})",context);
assert.equal(Object.keys(evidence.cases).length,10);
let checked=0;
function check(csv){
    show();
    const num=nodes.goods.value==="100"?3:2;
    assert.equal(active().length,num);
    assert.equal(nodes.ruleP.hidden,num===2);
    assert.equal(nodes.chart.innerHTML.match(/<polyline/g).length,num);
    assert.equal(nodes.chart.innerHTML.match(/<circle/g).length,50*num);
    for(const id of tableIds){
        const body=nodes[id].innerHTML;
        assert.ok(!/NaN|undefined|Infinity|null/.test(body),id);
        assert.equal((body.match(/<th class="/g)||[]).length,num);
        assert.equal(/P · Pito/.test(body),num===3);
    }
    const s=[nodes.book,nodes.group,nodes.identity,nodes.weight,nodes.job].map(d=>d.value).join('.');
    for(const k of active()){
        const c=at(k);
        assert.equal(c.seed,Number(nodes.seed.value));
        assert.equal(c.goods,Number(nodes.goods.value));
        assert.ok(nodes.macro.innerHTML.includes(fmt(c.outcomes.living_standard_median,2)));
        assert.ok(nodes.route.innerHTML.includes(pct(c.sales[s].both_material_3)));
        assert.ok(nodes.money.innerHTML.includes(pct(c.products[nodes.group.value].payment_share)));
        assert.ok(nodes.audit.textContent.includes(nodes.seed.value));
    }
    if(csv){
        const text=exportRows();
        assert.ok(!text.match(/(NaN|null|Infinity|undefined)/));
        const [header,...rows]=text.trimEnd().split('\r\n').map(row=>row.split(';'));
        assert.equal(rows.filter(x=>x[menus.length]==="curve").length,num*50);
        assert.equal(rows.filter(x=>x[menus.length]==="grid").length,num*9);
        for(const row of rows){
            assert.equal(row.length,header.length);
            assert.ok(active().includes(row[menus.length+2]));
            assert.ok(row.at(-1)===""||Number.isFinite(Number(row.at(-1).replace(',','.'))));
            assert.ok(menus.every((id,i)=>nodes[id].value===row[i]));
        }
    }
    checked++;
}
for(const s of ['2129','2131']){
    nodes.seed.value=s;
    for(const q of ['30','100']){
        nodes.goods.value=q;
        for(const id of menus.slice(2)){
            const original=nodes[id].value;
            for(const opt of nodes[id].options){
                nodes[id].value=opt.value;
                check(true);
            }
            nodes[id].value=original;
        }
        window.innerWidth=390;
        for(const a of nodes.group.options)for(const b of nodes.book.options)
            for(const c of nodes.identity.options)for(const d of nodes.weight.options)
                for(const e of nodes.job.options){
                    nodes.group.value=a.value; nodes.book.value=b.value; nodes.identity.value=c.value;
                    nodes.weight.value=d.value; nodes.job.value=e.value;
                    check(false);
                }
        window.innerWidth=1200;
    }
}
nodes.caseStudy.scrollIntoView=()=>{};
nodes.caseStudy.focus=()=>{};
vm.runInContext('chooseCase()',context);
check(true);
assert.equal(nodes.caseDetails.hidden,false);
assert.equal(nodes.pickCase.hidden,true);
const witness=at("V").example;
const days=witness.amounts;
assert.deepEqual([witness.good,witness.sender,witness.receiver,witness.baseline],[15,6031,6423,256]);
assert.equal((nodes.days.innerHTML.match(/<i class/g)||[]).length,100);
assert.equal((nodes.days.innerHTML.match(/class="met"/g)||[]).length,
    days.reduce((n,r)=>n+Number(r.fifo>=256)+Number(r.lifo>=256),0));
for(const [lo,hi,count] of [[451,475,6],[476,500,10]]){
    assert.equal(days.filter(d=>d.day>=lo && d.day<=hi && d.fifo>=256 && d.lifo>=256).length,count);
}
assert.equal((exportRows().match(/g15_6031_6423/g)||[]).length,days.length*2);
nodes.goods.value='100';
check(true);
assert.equal(nodes.caseDetails.hidden,true);
assert.equal(exportRows().includes("g15_6031_6423"),false);
assert.equal(pct(null),'ei osuutta');
assert.notEqual(pct(0),pct(null));
assert.throws(()=>pct(NaN));
assert.throws(()=>pct(2));
console.log(checked,'view combinations OK');
