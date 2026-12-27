"""Read-only block-leader intervals around existing search/commit grid barriers."""
from __future__ import annotations

import re


GRID_WAIT_FIELDS = ('search_sum_ns', 'search_max_ns', 'search_calls',
    'commit_sum_ns', 'commit_max_ns', 'commit_calls')
GRID_WAIT_BLOCK = re.compile(r'/\* EM_GRID_WAIT_DIAGNOSTIC_BEGIN \*/.*?'
    r'/\* EM_GRID_WAIT_DIAGNOSTIC_END \*/\n', re.DOTALL)


def grid_wait_profile_source(source):
    """Measure the two existing loop barriers, without inserting synchronization."""
    original=source
    def diagnostic(code):
        return ('/* EM_GRID_WAIT_DIAGNOSTIC_BEGIN */\n'+code+
            '\n/* EM_GRID_WAIT_DIAGNOSTIC_END */\n')
    declaration='    const int cells=F*G;'
    if source.count(declaration)!=1:
        raise ValueError('Unexpected grid-wait declaration anchor')
    source=source.replace(declaration,diagnostic(
        '    Key* grid_wait_profile=profile+9+4*gridDim.x;\n'
        '    Key grid_wait_mark=0;')+declaration)
    for phase,outer_index in enumerate((1,6)):
        anchor=('        session_barrier(grid);\n'
            f'        if(tid==0) {{Key now=diagnostic_timer();profile[{outer_index}]')
        if source.count(anchor)!=1:
            raise ValueError('Unexpected grid-wait barrier anchor')
        before=diagnostic('        if(threadIdx.x==0) grid_wait_mark=diagnostic_timer();')
        after=diagnostic(f'''        if(threadIdx.x==0) {{
            const Key elapsed=diagnostic_timer()-grid_wait_mark;
            Key* row=grid_wait_profile+blockIdx.x*6+{phase*3};
            row[0]+=elapsed;row[1]=max(row[1],elapsed);++row[2];
        }}''')
        source=source.replace(anchor,before+'        session_barrier(grid);\n'+
            after+anchor.split('\n',1)[1])
    if GRID_WAIT_BLOCK.sub('',source)!=original:
        raise ValueError('Grid-wait diagnostics modified original code')
    return source


def grid_wait_profile_result(values,blocks,iterations):
    if len(values)!=blocks*len(GRID_WAIT_FIELDS):
        raise ValueError('Invalid grid-wait diagnostic arena')
    rows=[]
    for block in range(blocks):
        row={name:int(value) for name,value in zip(GRID_WAIT_FIELDS,
            values[block*6:(block+1)*6])}
        assert row['search_calls']==row['commit_calls']==iterations
        for phase in ('search','commit'):
            assert row[f'{phase}_sum_ns']>=row[f'{phase}_max_ns']
        rows.append(dict(block=block,**row))
    return dict(blocks=rows,leader_seconds={phase:rows[0][f'{phase}_sum_ns']/1e9
        for phase in ('search','commit')},
        block_sum_range_seconds={phase:[
            min(row[f'{phase}_sum_ns'] for row in rows)/1e9,
            max(row[f'{phase}_sum_ns'] for row in rows)/1e9]
            for phase in ('search','commit')},
        scope='Per-block leader elapsed wall time immediately around EXISTING loop '
            'barriers. Includes barrier execution, waiting, timer overhead and preemption. '
            'Block intervals overlap; NEVER sum them as exclusive costs or infer a '
            'speed bound. Instrumented costs are not uninstrumented performance evidence.')
