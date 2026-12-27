"""Read-only detail timers/counters; never a performance or economic variant."""
from __future__ import annotations

import re


TRANSACTION_TIMES = ('target_access', 'ratio_and_quote_access', 'live_capacity_checks',
    'trace_and_rejection_publication', 'accepted_flow_terms',
    'accepted_gain_and_prices', 'accepted_commit_publication')
TRANSACTION_COUNTS = ('target_calls', 'target_cache_misses', 'ratio_calls',
    'trace_events', 'accepted_plans', 'nonpositive_targets', 'retailer_cap_visits',
    'consumer_cap_visits', 'reason_0', 'reason_1', 'reason_2', 'reason_3', 'reason_4',
    'reason_5', 'no_winner_terminal', 'attempt_limit_terminal')

DETAIL_BLOCK = re.compile(r'/\* EM_TRANSACTION_DIAGNOSTIC_BEGIN \*/.*?'
    r'/\* EM_TRANSACTION_DIAGNOSTIC_END \*/\n', re.DOTALL)


def transaction_profile_source(source):
    """Append diagnostics after existing profile counters; preserve every operation."""
    original=source
    def diagnostic(code):
        return ('/* EM_TRANSACTION_DIAGNOSTIC_BEGIN */\n'+code+
                '\n/* EM_TRANSACTION_DIAGNOSTIC_END */\n')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'Unexpected transaction profile anchor: {old!r}')
        source=source.replace(old,new)
    def before(anchor,code):
        edit(anchor,diagnostic(code)+anchor)
    def after(anchor,code):
        edit(anchor,anchor+diagnostic(code))
    def stamp(index):
        return (f'{{Key now=diagnostic_timer();transaction_profile[{index}]+=now-transaction_mark;'
                'transaction_mark=now;}')

    before('    const int cells=F*G;',
        '    Key* transaction_profile=profile+9+4*gridDim.x;\n'
        f'    Key* transaction_counts=transaction_profile+{len(TRANSACTION_TIMES)};')
    before('                double maximum=s.maximum_need(need,deal);',
        '                ++transaction_counts[0];\n'
        '                if(!target_valid[need]) ++transaction_counts[1];\n'
        '                Key transaction_mark=diagnostic_timer();')
    after('                double maximum=s.maximum_need(need,deal);',stamp(0))
    terminal='            if(need<0 || control[0]>=max_attempts) {control[2]=1;}'
    edit(terminal,terminal[:-1]+diagnostic('++transaction_counts[need<0?14:15];')+terminal[-1])
    # The final attempt stops the loop before it can revisit the entry guard.
    before('                    if(control[0]>=max_attempts) control[2]=1;',
           '                    if(control[0]>=max_attempts) ++transaction_counts[15];')
    nonpositive='                if(maximum<=0.) {control[2]=1;}'
    edit(nonpositive,nonpositive[:-1]+diagnostic('++transaction_counts[5];')+nonpositive[-1])
    before('                    double incoming=quotes[peer+3*G+need], outgoing=quotes[peer+4*G+offer];',
        '                    ++transaction_counts[2];transaction_mark=diagnostic_timer();')
    before('                    double quantity=(((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing)/fmax(ratio,EPS);',
        stamp(1))
    after('                            bool retailer=roles[row*G+offer]==11;',
        '++transaction_counts[retailer?6:7];')
    before('                    double* event=trace+(long long)control[0]*10;',stamp(2))
    before('                    if(reason) {forbidden[need*G+offer]=1;dirty[need]=1;best[need]=INVALID_KEY;}',
        '                    ++transaction_counts[3];++transaction_counts[8+reason];')
    rejected='                    if(reason) {forbidden[need*G+offer]=1;dirty[need]=1;best[need]=INVALID_KEY;}'
    edit(rejected,rejected[:-1]+diagnostic(stamp(3))+rejected[-1])
    before('                        ++control[1];',stamp(3)+'\n++transaction_counts[4];')
    before('                        double out=quantity*ratio/fmax(outgoing,EPS), peer_out=quantity/fmax(incoming,EPS), peer_in=quantity*ratio;',
        'transaction_mark=diagnostic_timer();')
    before('                        double me=(double)__fdiv_rn(',stamp(4))
    before('                        commit={1,need,offer,f,row,(int)indexes_active,(int)(cm>1. && cf>1.),',stamp(5))
    after('                            own_before,peer_need_before,peer_offer_before};',stamp(6))
    # Reversibility proves no original arithmetic, branch, store or barrier changed.
    if DETAIL_BLOCK.sub('',source)!=original:
        raise ValueError('Transaction diagnostics modified original code')
    return source


def transaction_profile_result(values):
    expected=len(TRANSACTION_TIMES)+len(TRANSACTION_COUNTS)
    if len(values)!=expected:
        raise ValueError('Invalid transaction diagnostic counter count')
    count_values=values[len(TRANSACTION_TIMES):]
    counts={name:int(value) for name,value in zip(TRANSACTION_COUNTS,count_values)}
    assert counts['trace_events']==sum(counts[f'reason_{i}'] for i in range(6))
    assert counts['accepted_plans']==counts['reason_0']
    assert counts['ratio_calls']==counts['trace_events']
    assert counts['target_calls']==counts['ratio_calls']+counts['nonpositive_targets']
    assert counts['retailer_cap_visits']+counts['consumer_cap_visits']<=counts['ratio_calls']
    return dict(seconds={name:int(value)/1e9 for name,value in zip(TRANSACTION_TIMES,values)},
        counts=counts,scope='Nested leader wall-time intervals, original operations retained. '
            'Includes timers/counter overhead and stalls; NOT hardware-exclusive arithmetic '
            'time or speed evidence. Do not add to outer critical-path intervals.')
