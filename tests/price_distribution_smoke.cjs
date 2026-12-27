// Run with Node after generating the self-contained HTML. No browser dependencies.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../scripts/price_distribution.html'), 'utf8').replaceAll('\r\n','\n');
const report = fs.readFileSync(process.argv[2] || 'experiment_results/price_distribution.html', 'utf8').replaceAll('\r\n','\n');
const text = report.match(/<script type="application\/json" id="raw">([\s\S]+?)<\/script>/)[1];
const script = source.match(/<script>([\s\S]+?)<\/script>/)[1];
assert.ok(report.includes(script), 'Regenerate report from current template');

class Element {
    constructor() {
        this.value = this.innerHTML = this.textContent = '';
        this.children = [];
    }
    append(child) {
        this.children.push(child);
        if (!this.value && child.value) this.value = child.value;
    }
    replaceChildren(...nodes) {
        this.value = this.innerHTML = this.textContent = '';
        this.children = [];
        nodes.forEach(o => this.append(o));
    }
    addEventListener() {}
}
class Option {
    constructor(label, value) { this.value = String(value); this.text = label; }
}

const nodes = {};
const selects = [];
for (const [, id] of source.matchAll(/\bid="([^"]+)"/g)) {
    assert.ok(!nodes[id], 'Duplicate id ' + id);
    nodes[id] = new Element();
}
for (const [, id, body] of source.matchAll(/<select id="([^"]+)">([\s\S]*?)<\/select>/g)) {
    for (const [, v] of body.matchAll(/<option value="([^"]+)"/g)) nodes[id].append(new Option(v,v));
    selects.push(nodes[id]);
}
nodes.raw.textContent = text;
const document = {
    getElementById: name => nodes[name],
    createElement: () => new Element(),
    querySelectorAll: () => selects
};
const context = vm.createContext({document, Option});
vm.runInContext(script, context);  // Only the repository template supplies code, never the artifact.
const {data, refresh, db, track, pct, showWidths, showForced, showRecurrence, showSuppliers, supplierContrast} =
    vm.runInContext('({data, refresh, db, track, pct, showWidths, showForced, showRecurrence, showSuppliers, supplierContrast})', context);
const matrix = [...new Map(data.map(r => [[r.population,r.policy,r.seed,r.end].join('/'),r])).values()];
assert.equal(matrix.length, db.windows);
let checked = 0;
for (const r of matrix) {
    for (const [order, group] of [['both','all'],['fifo','g0'],['lifo','common'],['both','g29']]) {
        for (const [k,v] of Object.entries({...r, order, group})) {
            if (['order','group','population','policy','seed','end'].includes(k)) nodes[k].value=String(v);
        }
        nodes.relay.value=nodes.relay.children[checked%nodes.relay.children.length].value;
        nodes.workmode.value=nodes.workmode.children[checked%3].value;
        nodes.chart.value=nodes.chart.children[checked%nodes.chart.children.length].value;
        refresh();
        for (const el of selects) {
            if (el.children.length) assert.ok(el.children.some(o=>o.value===el.value), el.value);
        }
        assert.equal(nodes.seed.value,String(r.seed));
        assert.equal(nodes.end.value,String(r.end));
        assert.equal(nodes.policy.value,r.policy);
        assert.equal(nodes.bars.innerHTML.match(/data-good="/g).length,30);
        assert.equal(nodes.bars.innerHTML.match(/aria-pressed="true"/g)?.length || 0,Number(group.startsWith('g')));
        assert.ok(nodes.info.textContent.includes(r.policy));
        for (const [id,el] of Object.entries(nodes)) {
            if (id==='raw') continue;
            assert.doesNotMatch(el.innerHTML+el.textContent+el.children.map(o=>o.textContent || '').join(''),/NaN|Infinity|undefined/,id);
        }
        if (group.startsWith('g')) assert.equal(nodes.olderRepeat.hidden,true);
        const paired = matrix.some(t=>t.population!==r.population && t.policy===r.policy &&
            t.seed===r.seed && t.sample===r.sample && t.end===r.end);
        if (db.keys.includes('farm_hub')) assert.equal(nodes.scales.hidden,!paired);
        if (paired && !nodes.scales.hidden) {
            assert.equal(nodes.sizechoice.hidden,group.startsWith('g'));
            assert.match(nodes.sizerows.innerHTML,/3 000[\s\S]+10 000/);
            assert.match(nodes.sizerange.textContent,/prosenttiyksikköä/);
            if (order!=='both') {
                const t=data.find(v=>v.population===r.population && v.policy===r.policy && v.end===r.end &&
                    v.seed===r.seed && v.group===group && v.order===order);
                if (group.startsWith('g')) assert.ok(nodes.sizerows.innerHTML.includes(pct(t.farm_hub)));
            }
        } else assert.equal(nodes.sizerows.innerHTML,'');
        nodes.sizemode.value=checked%2?'units':'equal';
        const row=data.find(t=>t.population===r.population && t.policy===r.policy && t.seed===r.seed &&
            t.end===r.end && t.group===group && t.order===(order==='both'?'fifo':order));
        if (order!=='both') assert.equal(nodes.repeat.hidden,!Number.isFinite(row.fresh_late_share));
        if (nodes.repeat.hidden) assert.equal(nodes.examples.children.length,0);
        if (!nodes.repeat.hidden) assert.ok(nodes.examples.children.length>0);
        const frow=(db.focusPanel||[]).find(w=>['seed','population','policy','end','sample'].every(k=>r[k]===w[k]));
        assert.equal(nodes.headroom.hidden,!frow);
        const good=db.groups[group][0];
        assert.ok(nodes.focus.textContent.startsWith('g'+good+' ·'));
        if(frow) {
            assert.ok(nodes.workwhere.textContent.includes('g'+good+' · kierrokset '+r.sample+'–'+r.end));
            const metric=(key)=>frow.series[nodes.workmode.value][good][db.focusKeys.indexOf(key)];
            assert.ok(nodes.worksummary.innerHTML.includes(pct(metric('time_share'))));
            assert.ok(nodes.workbars.innerHTML.includes(pct(metric('stock_time'))));
        } else {
            for(const id of ['workbars','workwhere','worksummary','workhours','workreason'])
                assert.equal(nodes[id].innerHTML+nodes[id].textContent,'');
        }
        const joint=db.consensus.find(w=>['seed','population','policy','end','sample'].every(k=>r[k]===w[k]));
        const expectedJoint=joint?.goods[0][nodes.relay.value].joint;
        assert.equal(nodes.examples.children.some(v=>v.textContent==='Sama toimitus myös aiemmin?'),!!expectedJoint);
        if (order==='fifo') assert.ok(nodes.summary.innerHTML.includes(pct(row.any_intermediary)));
        const suppliers=(db.suppliers||[]).filter(w=>['population','seed','policy','end'].every(k=>w[k]===r[k]));
        assert.equal(nodes.suppliers.hidden,!suppliers.length);
        if (!suppliers.length) {
            assert.equal(nodes.suproutes.innerHTML,'');
        } else {
            assert.equal(suppliers.length,2);
            assert.equal(nodes.mixview.hidden,group.startsWith('g'));
            assert.equal((nodes.mixrows.innerHTML.match(/class="supmix"/g)||[]).length,group.startsWith('g')?0:3);
            assert.ok(nodes.suproutes.innerHTML.includes('Erillinen kerääjä ennen tukkua'));
            assert.ok(!/NaN|undefined|Infinity/.test(nodes.supcounts.innerHTML + nodes.suproutes.innerHTML));
            if (group.startsWith('g') && order!=='both') {
                const f=suppliers.find(w=>w.order===order);
                const i=+group.slice(1);
                const v=(c,k)=>f.series[c][i][db.supplierKeys.indexOf(k)];
                if(v('small','traced')>0&&v('large','traced')>0) {
                    for (const c of ['small','large'])
                        assert.ok(nodes.suproutes.innerHTML.includes(pct(v(c,'farm_hub')/v(c,'traced'))));
                }
            }
        }
        nodes.suppliermode.value=['pooled','common','equal'][checked%3];
        ++checked;
    }
}
if (db.supplierKeys) {
    const keys=db.supplierKeys;
    db.supplierKeys=['x','mass'];
    const books=[{series:{small:[[0,1],[9,9],[3,3]],large:[[0,5],[1,1],[0,0]]}}];
    for (const pooled of [true,false]) {
        const c=supplierContrast(books,[0,1,2],'x','mass',pooled?'pooled':'equal');
        assert.equal(c.n,2);
        assert.equal(c.values[0],pooled ? .9 : .5);
        assert.equal(c.values[1],pooled?1/6:.5);
        assert.equal(supplierContrast(books,[2],'x','mass',pooled?'pooled':'equal').values[0],null);
    }
    const groups = [{series:{small:[[1.8,9],[.9,1]],large:[[.1,1],[7.2,9]]}}];
    const c=supplierContrast(groups,[0,1],'x','mass','common');
    const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-10);
    close(c.change,-.46); close(c.mix,-.56); close(c.within,.1);
    close(c.values[0],.55); close(c.values[1],.45);
    db.supplierKeys=keys;
}
assert.match(track(null),/missing/);
assert.match(track(0),/width:0%/);
assert.equal(pct(null),'ei tietoa');
showWidths([{}]); showForced([{}]); showRecurrence([{}]); showSuppliers([{}]);
for (const id of ['widths','forced','repeat','suppliers']) assert.ok(nodes[id].hidden,id);
for (const id of ['sectionview','forcedrows','timeframe','fresh','recurrent','examples','supcounts','supnote','suproutes','mixrows']) {
    assert.equal(nodes[id].innerHTML,'');
    assert.equal(nodes[id].children.length,0);
}
console.log(matrix.length + ' windows, ' + checked + ' selections, missing vs zero and reset OK');
