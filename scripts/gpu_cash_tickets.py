"""Private G60 diagnostic: emit accepted receipts after releasing the lock.

Changes only observation in a disposable copy of the CUDA program. Never
publish it as the original engine. Use the same-run full tape to validate
the ordered compact tape before timing an experiment.
"""
from __future__ import annotations

import hashlib

import numpy as np

from scripts import gpu_route_live as live
from scripts.parallel_lab import day, money_flow as money

I = np.int32
SHAPE = """
struct CashTicket {
    unsigned long long tag;
    double q,z;
    float tx,ty;
};
static_assert(sizeof(CashTicket)==32,"Unexpected padding");
constexpr unsigned CASHMASK=(1u<<25)-1;
"""
EXTRA = """
        ,CashTicket* slips,unsigned* cursor_cash,unsigned max_cash,
        unsigned* ordered_cash,int* receipt_fault
"""
RECORD = """
            if(forbid>=0 && b.paid){
                unsigned pos=atomicAdd(cursor_cash,1u);
                if(pos>=max_cash){
                    ordered_cash[a*limit+settled]=CASHMASK;
                    atomicExch(receipt_fault,21);
                }
                else {
                    int s=b.slot, p=int(m.info[m.base(s)]);
                    Key tag=Key(ids[a])|(Key(p)<<20)|(Key(b.x)<<40)
                            |(Key(b.y)<<47)|(Key(inventory_stage)<<54);
                    slips[pos]=CashTicket{tag,b.quantity,b.quantity*b.rate,
                                          m.peer(s,IN,b.x),m.peer(s,OUT,b.y)};
                    ordered_cash[a*limit+settled]=(unsigned(s)<<25)|pos;
                }
            }
"""
# Read the accepted-event sequence, not a rescan of trial cells. Device
# offsets encode a ticket and the original local slot in one uint32.
UNPACK = """
        const unsigned packed=ordered_cash[slot*cap+i], pos=packed&CASHMASK;
        if(pos>=max_cash){atomicExch(fault,22);continue;}
        const CashTicket r=records[pos];
        int b=int((r.tag>>20)&1048575), x=int((r.tag>>40)&127);
        int y=int((r.tag>>47)&127), friend_slot=int(packed>>25);
        if(int(r.tag&1048575)!=owner || (r.tag>>54)!=stage || x==y || x>=G ||
           y>=G || b>=n || b==owner || friend_slot>=G || links[owner*G+friend_slot]!=b ||
           !(r.tx>0.f && r.tx<=1.f && r.ty>0.f && r.ty<=1.f)){
            atomicExch(fault,23);continue;
        }
        double q=r.q, z=r.z;
        double debit=z/fmax(double(r.ty),double(1.e-6f)), give=q/fmax(double(r.tx),double(1.e-6f));
"""
BACK = """
                unsigned prev=ordered_cash[slot*cap+j]&CASHMASK;
                if(prev>=max_cash){atomicExch(fault,24);break;}
                const auto last=records[prev].tag;
                if(int((last>>40)&127)==y) {
                    bool same=int((last>>20)&1048575)==b, inverse=int((last>>47)&127)==x;
"""
# One thread per customer, used only in double accounting tests. Compare
# every ordered row including the fields used for fees and adjacent trades.
MATCH = """
extern "C" __global__ void audit_cash(int cap,int stage,const int* ids,
        const int* trials,const int* paid,const double* full,const CashTicket* slips,
        const unsigned* seq,unsigned capacity,int* fault) {
    int a=blockIdx.x, count=trials[a];
    if(count<0 || count>cap || paid[a]<0 || paid[a]>count) {atomicExch(fault,25);return;}
    int v=0;
    for(int j=0;j<count;++j) {
        const double* r=full+13*(a*cap+j);
        if(r[6]!=0.)continue;
        if(v>=paid[a]){atomicExch(fault,26);return;}
        unsigned entry=seq[a*cap+v++], pos=entry&CASHMASK;
        if(pos>=capacity) {atomicExch(fault,27);return;}
        CashTicket t=slips[pos];
        if(ids[a]!=r[0] || int(t.tag&1048575)!=r[0] || int(t.tag>>54)!=stage ||
            r[1]!=(stage?1.:2.) || int((t.tag>>20)&1048575)!=r[2] ||
            int((t.tag>>40)&127)!=r[3] || int(entry>>25)!=r[4] || int((t.tag>>47)&127)!=r[5] ||
            t.q!=r[9] || t.z!=r[9]*r[10] || t.tx!=r[11] || t.ty!=r[12]){
            atomicExch(fault,28);return;
        }
    }
    if(v!=paid[a])atomicExch(fault,29);
}
"""


def replace_once(src,old,new):
    if src.count(old)!=1:
        raise ValueError('Unrecognized recording site')
    return src.replace(old,new)


def emitter(*, guarded=False):
    source = day.program(8,True,True)
    if hashlib.sha256(source.encode()).hexdigest()!=live.BASE:
        raise ValueError('Unreviewed source')
    tag = 'extern "C" __global__ void inventory('
    source = replace_once(source,tag,SHAPE+tag)
    tag = 'double* decisions,int* payments, double* compact'
    source = replace_once(source,tag,tag+EXTRA)
    at = 'tracing==1?decisions+13*(a*limit+tried):nullptr,bank,a*limit+tried);'
    source=replace_once(source,at,at+RECORD)
    if guarded:
        source=replace_once(source,'(1u<<25)-1','(1u<<26)-1')
        source=replace_once(source,'unsigned* ordered_cash','unsigned long long* ordered_cash')
        source=replace_once(source,'unsigned(s)<<25','static_cast<unsigned long long>(s)<<26')
    return source


def consume(*, guarded=False):
    source = live.daily_only(money.SOURCE.read_text(encoding='utf-8'))
    source = replace_once(source,'const double* records,','const CashTicket* records,')
    source = replace_once(source,'unsigned* pair_goods) {',
                          'unsigned* pair_goods,const unsigned* ordered_cash,unsigned max_cash) {')
    p = source.index('        const double* r=records+')
    q = source.index('        int a=owner*G+y',p)
    source = source[:p]+UNPACK+source[q:]
    p = source.index('                const double* last=records+')
    q = source.index('                    int kind=',p)
    source=SHAPE+source[:p]+BACK+source[q:]+MATCH
    if guarded:
        for old,new in (('(1u<<25)-1','(1u<<26)-1'),
                        ('unsigned* ordered_cash','unsigned long long* ordered_cash'),
                        ('unsigned* seq,','unsigned long long* seq,'),
                        ('unsigned packed=ordered_cash','unsigned long long packed=ordered_cash'),
                        ('unsigned entry=seq','unsigned long long entry=seq'),
                        ('packed>>25','packed>>26'),('entry>>25','entry>>26')):
            source=replace_once(source,old,new)
    return source


def compile_all(cp):
    a,b = emitter(),consume()
    kernels = day.precise(cp,a),day.precise(cp,b)
    return (kernels[0].get_function('inventory'),kernels[1],
            hashlib.sha256(a.encode()).hexdigest(),hashlib.sha256(b.encode()).hexdigest())


def guard_capacity(width,chunk):
    # Keep one full inventory dispatch in reserve, even if every attempt succeeds.
    limit=int(width)*money.TAPE+int(chunk)
    if not (1<=width and 1<=chunk and limit<1<<26):
        raise ValueError('Receipt offsets too large for full-group buffer')
    return limit


class Emitter(live.Compact):
    def __init__(self, dev, module, emit, stream, *, shadow=None,shared=False,guarded=False):
        self.guarded=guarded
        self.reserve=guard_capacity(dev.width,stream.chunk) if guarded else stream.chunk
        self.emit, self.daily = emit[:2]
        self.match = self.daily.get_function('audit_cash')
        self.shadow = shadow
        if not 1<=stream.chunk<1<<25:
            raise ValueError('Receipt does not fit')
        super().__init__(dev,module,self.daily,stream,shadow=shadow,slips=True,shared=shared)
        self.index = self.cp.empty((dev.width,money.TAPE),self.cp.uint64 if guarded else self.cp.uint32)

    def start_recording(self,module,capacity,stream):
        super().start_recording(module,self.reserve,stream)

    def capture(self,grid,block,args):
        d = self.bound
        if not (int(args[0])==int(args[1])==100 and args[2]==money.TAPE and args[3]==0
                and args[10] is d.idle and args[11] is args[13] is d.trace and args[12] is d.pay
                and args[16] is d.serial and args[17] is d.tickets and args[25] in (0,1)
                and grid[0]==len(args[4]) and grid[0]<=d.width):
            raise ValueError('Unrecognized G60 signature')
        extra = (self.out,self.head,np.uint32(self.capacity),self.index,self.recording_fault)
        a = list(args)
        if self.shadow is not None:
            a[3] = I(1)
            a[11] = a[13] = self.shadow.trace
            a[17] = self.shadow.tickets
        self.emit(grid,block,tuple(a[:14])+extra+tuple(a[14:]))
        stage, ids = a[25],a[4]
        if self.shadow is not None:
            self.match(grid,(1,),(I(money.TAPE),stage,ids,d.idle,d.pay,self.shadow.trace,
                       self.out,self.index,np.uint32(self.capacity),self.recording_fault))
            ref = self.shadow
            ref.count_legs(grid,(128,), (d.p,I(money.TAPE),stage,ids,d.idle,ref.trace,
                ref.ask,d.pages.finished,d.links,d.back,ref.cash,ref.flags,ref.first,ref.totals,
                ref.seen,ref.ledger,ref.keys,ref.sent,ref.got,np.uint64(ref.size-1),ref.fault,
                ref.pair_goods))
        self.count_legs(grid,(128,), (d.p,I(money.TAPE),stage,ids,d.pay,self.out,
            self.ask,d.pages.finished,d.links,d.back,self.cash,self.flags,self.first,self.totals,
            self.seen,self.ledger,self.keys,self.sent,self.got,np.uint64(0),self.fault,
            self.pair_goods,self.index,np.uint32(self.capacity)))
        self.turns += int(grid[0])
        if self.guarded:
            if int(self.head.get()[0])>=self.stream.chunk:
                self.flush()
        elif self.turns >= self.capacity//128:
            self.flush()
