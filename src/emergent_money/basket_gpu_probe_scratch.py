"""Fixed-capacity trace-tail binding for isolated computational diagnostics."""


def bind_trace_tail(source, capacity):
    """Scratch follows ALLOCATED capacity, even when reset lowers its limit."""
    anchor='trace+(long long)max_attempts*10'
    if source.count(anchor)!=1 or type(capacity) is not int or capacity<=0:
        raise ValueError('Expected one trace-tail anchor and a positive integer capacity')
    return source.replace(anchor,f'trace+(long long){capacity}*10')
