// Test only the checked-in rendering code against a verified, static page.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const template = fs.readFileSync(path.join(__dirname,'../scripts/price_assortment_view.html'),'utf8').replaceAll('\r','');
const file = fs.readFileSync(process.argv[2] || 'experiment_results/price_assortment.html','utf8').replaceAll('\r','');
const raw = file.match(/<script type="application\/json" id="raw">([\s\S]+?)<\/script>/)[1];
assert.ok(file === template.replace('__PRICE_EVIDENCE__',()=>raw),'Regenerate report from current template');
const script = template.match(/<script>([\s\S]+?)<\/script>/)[1];
const nodes = {};
const menus = [];
for(const [,id] of template.matchAll(/\bid="([^"]+)"/g)){
    assert.ok(!nodes[id],id);
    nodes[id] = {value:'',textContent:'',innerHTML:'',addEventListener(){}};
}
for(const [,id,html] of template.matchAll(/<select id="([^"]+)">([\s\S]*?)<\/select>/g)){
    const options = Array.from(html.matchAll(/<option value="([^"]+)">([^<]+)<\/option>/g),
        ([,value,textContent])=>({value,textContent}));
    Object.assign(nodes[id],{value:options[0].value,options,
        getOptions(){ return options.filter(o=>o.value===this.value); }});
    Object.defineProperty(nodes[id],'selectedOptions',{get(){return this.getOptions();}});
    menus.push(nodes[id]);
}
nodes.raw.textContent = raw;
const document = {getElementById:key=>nodes[key], querySelectorAll:()=>menus};
const context = vm.createContext({document});
vm.runInContext(script,context);
const {show,makeList,evidence,pct,productList,exportRows} =
    vm.runInContext('({show,makeList,evidence,pct,productList,exportRows})',context);

const options = key=>nodes[key].options.map(x=>x.value);
assert.equal(Object.keys(evidence.pairs).length,4);
assert.notEqual(pct(0),pct(1.e-10));
assert.notEqual(pct(null),pct(0));
let views=0, listings=0;
for(const seed of options('seed'))for(const rule of options('rule'))for(const book of options('book')){
    nodes.seed.value=seed;
    nodes.rule.value=rule;
    nodes.book.value=book;
    const pair = evidence.pairs[seed+'_'+rule];
    for(const size of options('size'))for(const order of options('order')){
        nodes.size.value=size;
        nodes.order.value=order;
        makeList(pair);
        const t=nodes.catalogue.innerHTML;
        assert.equal((t.match(/scope="row"/g)||[]).length,Number(size));
        assert.equal((t.match(/class="low"/g)||[]).length,Math.ceil(size/4));
        const rows=productList(pair,size,book,order);
        const csv=exportRows(rows).trim().split('\r\n');
        assert.equal(csv.length,Number(size)+1);
        assert.equal(new Set(rows.map(r=>r.good)).size,Number(size));
        for(let i=0;i<rows.length;i++){
            const item=rows[i];
            assert.equal(Number(csv[i+1].split(';')[0]),item.good);
            assert.equal(csv[i+1].split(';').length,csv[0].split(';').length);
            assert.equal(item.share,pair[size].goods[item.good].share);
            assert.ok(item.lead_people>=0 && item.lead_people<=item.lead_days && item.lead_days<=50);
            assert.ok(item.lead_days ? item.lead_frequency*item.lead_people>=1-1.e-12 : item.lead_frequency===null);
            assert.ok(item.lead_continuity===null || item.lead_continuity>=0 && item.lead_continuity<=1);
            const frequency = csv[i+1].split(';')[csv[0].split(';').indexOf("lead_frequency")];
            assert.equal(frequency===""?null:Number(frequency.replace(",",".")),item.lead_frequency);
            assert.equal(item.top_share,pair[size].books[book].goods[item.good].top_share);
            const causes = Object.keys(item).filter(k=>k.startsWith('cause_'));
            assert.equal(causes.length,7);
            assert.ok(Math.abs(causes.reduce((s,k)=>s+item[k],0)-1)<1.e-9);
            for(const k of ['fastest_focus','fastest_share','cause_limited_space','cause_limited_time']){
                const ck=csv[0].split(';').indexOf(k);
                assert.ok(ck>=0 && item[k]>=0 && item[k]<=1.00001);
                assert.equal(Number(csv[i+1].split(';')[ck].replace(',','.')),item[k]);
            }
            if(order==='good')assert.equal(item.good,i);
            else if(i)assert.ok((item[order]??-1)<=(rows[i-1][order]??-1));
        }
        listings++;
    }
    nodes.size.value='30';
    for(const group of options('group'))for(const weight of options('weight')){
        nodes.group.value=group;
        nodes.weight.value=weight;
        nodes.measure.value=options('measure')[views%options('measure').length];
        show();
        for(const id of ['living','margin','alternate','goal','wealth','costs','makers','pay','routes','use','roles','hub','collector','suppliers','catalogue','trend']){
            assert.ok(nodes[id].innerHTML.length>25);
            assert.doesNotMatch(nodes[id].innerHTML,/NaN|undefined|Infinity|null/);
        }
        for(const size of ['30','100']){
            const p=pair[size].books[book].groups[group][weight];
            assert.ok(nodes.alternate.innerHTML.includes('>'+pct(pair[size].decision.v_up)+'</td>'));
            assert.equal(pair[size].decision.actual_up,pair[size].decision[rule==='buffer-hold'?'a_up':'v_up']);
            assert.ok(nodes.goal.innerHTML.includes('>'+pct(pair[size].people.deep)+'</td>'));
            assert.ok(nodes.wealth.innerHTML.includes('>'+pct(pair[size].people.retention)+'</td>'));
            assert.ok(nodes.routes.innerHTML.includes('>'+pct(p.any_intermediary)+'</td>'));
            assert.ok(nodes.roles.innerHTML.includes('>'+pct(p.collector_wholesale)+'</td>'));
            assert.ok(nodes.pay.innerHTML.includes('>'+pct(pair[size].groups[group].payment_share)+'</td>'));
        }
        assert.equal((nodes.trend.innerHTML.match(/<circle /g)||[]).length,100);
        assert.equal((nodes.trend.innerHTML.match(/<polyline /g)||[]).length,2);
        views++;
    }
}
assert.equal(views,240);
let positions=0;
for(const seed of options('seed'))for(const rule of options('rule'))for(const book of options('book')){
    nodes.seed.value=seed;
    nodes.rule.value=rule;
    nodes.book.value=book;
    const pair = evidence.pairs[seed+'_'+rule];
    for(const group of options('group'))for(const weight of options('freshWeight'))for(const job of options('job')){
        nodes.group.value=group;
        nodes.freshWeight.value=weight;
        nodes.job.value=job;
        show();
        for(const id of ['targetBasket','mixBasket','directHub','assembly','whoContacts','whoLiving']){
            assert.ok(nodes[id].innerHTML.length>25);
            assert.doesNotMatch(nodes[id].innerHTML,/NaN|undefined|Infinity|null/);
        }
        assert.equal(nodes.tehtavat.hidden,false);
        assert.equal(nodes.kori.hidden,false);
        assert.ok(nodes.jobTitle.textContent.includes(nodes.job.selectedOptions[0].textContent));
        for(const size of ['30','100']){
            const w=pair[size].books[book].groups[group].fresh[weight];
            const selected=w.positions[job];
            assert.ok(nodes.targetBasket.innerHTML.includes('>'+pct(pair[size].basket.over_1pct)+'</td>'));
            assert.ok(nodes.mixBasket.innerHTML.includes('>g'+pair[size].basket.low+'</td>'));
            assert.ok(nodes.directHub.innerHTML.includes('>'+pct(w.depths.farm_hub.conditional)+'</td>'));
            assert.ok(nodes.assembly.innerHTML.includes('>'+pct(w.depths.collector_wholesale.recurrent)+'</td>'));
            assert.ok(nodes.whoContacts.innerHTML.includes('>'+pct(selected.partners_top)+'</td>'));
            assert.ok(nodes.whoLiving.innerHTML.includes('>'+pct(selected.living_bottom)+'</td>'));
        }
        positions++;
    }
}
assert.equal(positions,576);
console.log(positions,'role/chain panels verified');
assert.equal(listings,128);
console.log(views,'verified views and',listings,'product lists / CSV exports');

let opportunities=0;
for(const seed of options('seed'))for(const rule of options('rule'))for(const book of options('book')){
    nodes.seed.value=seed;
    nodes.rule.value=rule;
    nodes.book.value=book;
    const pair = evidence.pairs[seed+'_'+rule];
    for(const group of options('group'))for(const weight of options('lossWeight'))for(const day of options('moment')){
        nodes.group.value=group;
        nodes.lossWeight.value=weight;
        nodes.moment.value=day;
        show();
        for(const id of ['shelf','chance','arrivals','handling']){
            assert.ok(nodes[id].innerHTML.length>25);
            assert.doesNotMatch(nodes[id].innerHTML,/NaN|undefined|Infinity|null/);
        }
        assert.equal(nodes.saatavuus.hidden,false);
        for(const size of ['30','100']){
            const w=pair[size].books[book].groups[group].fresh[weight].access;
            const supply=pair[size].supply[day];
            assert.ok(nodes.shelf.innerHTML.includes('>'+pct(supply.complete)+'</td>'));
            assert.ok(nodes.chance.innerHTML.includes('>'+pct(supply.products[group].random3)+'</td>'));
            assert.ok(nodes.arrivals.innerHTML.includes('>'+pct(w.arrived_three)+'</td>'));
            assert.ok(nodes.handling.innerHTML.includes('>'+pct(w.tce_load_pooled)+'</td>'));
        }
        opportunities++;
    }
}
assert.equal(opportunities,288);
console.log(opportunities,'coverage and loss panels verified');
