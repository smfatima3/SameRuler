"""Offline rebuild with independent trace checks. Run with Python 3.10 or newer."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
from analyze import ARMS, read, analyze, gate, counts
import rtx_check
from sensitivity import compute as sensitivity
from figure import plot
from itertools import combinations

def main():
    root=Path(__file__).resolve().parent.parent
    raw=root/'SameRuler_RTX_2x2_1600.zip'
    out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'recomputed'
    out.mkdir(parents=True,exist_ok=True)
    if not __debug__:raise RuntimeError('Run without -O so that verification is active.')
    files,stream=rtx_check.read_export(raw)
    checked,report=rtx_check.verify(files,stream)
    assert report['full_export'] and not report['stop_file_present']
    report['trace_only']={a:rtx_check.compute(r) for a,r in checked.items()}
    report['pairwise']={f'{a} vs {b}':rtx_check.compare(checked[a],checked[b]) for a,b in combinations(ARMS,2)}
    meta,rows=read(raw)
    for a,r in rows.items():
        assert len(r)==400
        s=report['trace_only'][a]
        for floor in (55,60):
            d=gate(r,floor)['deadline_ms']
            assert d==s['earliest_trace_deadline_ms_by_recall_percent'][floor]
        assert counts(r,100)['timely_tp']==s['tp_by_100ms']
        assert counts(r,float('inf'))['timely_fp']==s['eventual_fp']
    report['independent_deadline_checks_passed']=True
    report['local_versions']=dict(python=sys.version.split()[0],numpy=np.__version__,matplotlib=matplotlib.__version__)
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    analyze(raw,out)
    sensitivity(raw,out)
    plot(raw,out)
    print('All 1,600 records verified. Two deadline calculations agree.')
if __name__=='__main__':main()
