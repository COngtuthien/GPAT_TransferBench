"""Shared academic narrative, tables, captions and equation traceability."""
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from collect_verified_results import OUT, BASE, NAMES, scalar
from complexity_tables import HEADERS as CX_HEADERS

TITLE = 'GPAT-TransferBench v1.0'
SUBTITLE = 'Complete previous-work scientific results compendium'
HEADERS = {'method_id':'Method','method':'Method','seed':'Seed','epoch':'Epoch index','ACER':'ACER ↓',
           'APCER':'APCER ↓','BPCER':'BPCER ↓','EER':'EER ↓','AUC':'AUC ↑','F1_spoof':'Spoof F1 ↑',
           'accuracy':'Accuracy ↑','balanced_accuracy':'Balanced accuracy ↑','TPR@FPR=1%':'TPR @ 1% ↑',
           'TPR@FPR=5%':'TPR @ 5% ↑','peak_sampled_process_vram_mib':'Sampled VRAM (MiB)',
           'delta_ACER_pp':'Δ ACER (pp)','delta_AUC_pp':'Δ AUC (pp)','relative_ACER_reduction_pct':'Relative ACER reduction (%)',
           'checkpoint_sha256':'Checkpoint SHA256','median_pixel_SD':'Median pixel SD','median_pixel_mean':'Median pixel mean',
           'ci95_lower':'Lower','ci95_upper':'Upper','usable_samples':'Frames','allocation_groups':'Groups',
           'canonical_videos':'Videos','point_estimate':'Point'}

def load(path):
    return json.loads((OUT/path).read_text())

def pandoc(args, text):
    executable=os.environ.get('PANDOC') or shutil.which('pandoc')
    if not executable:
        raise RuntimeError('Install Pandoc or set PANDOC to its executable path.')
    return subprocess.run([executable,*args],input=text,text=True,check=True,cwd=OUT,stdout=subprocess.PIPE).stdout

def csv_rows(path):
    with (OUT/path).open() as f:
        return [{k:scalar(v) for k,v in row.items()} for row in csv.DictReader(f)]

def display(row, column, tab):
    val=row.get(column,'N/A')
    if isinstance(val,(int,float)) and column in tab.get('thousands',()):
        return f'{val:,}' if isinstance(val,int) else f'{val:,.3f}'
    if column in tab['stats']:
        return f"{100*row[column+'_mean']:.3f} ± {100*row[column+'_sd']:.3f}"
    if isinstance(val,(int,float)) and column in tab['percent']:
        return f'{100*val:.3f}'
    if isinstance(val,float):
        return f'{val:.{9 if column=="threshold" else 3}f}'
    if column in ('checkpoint_sha256','sha256') and isinstance(val,str) and len(val)==64:
        return val[:16]+'…'
    if column in ('method','method_id'):
        return {'E04':'E04*','E06b':'E06b (B)'}.get(val,val)
    return str(val)

def escape(value):
    return str(value).replace('|',r'\|').replace('\n',' ').replace('<','&lt;')

def report_table(key, tab):
    rows=csv_rows(tab['path'])
    cols=tab['columns']
    cap=20 if key in ('T04','T24') or 25<=int(key[1:])<=34 else len(rows)
    names={**HEADERS,**CX_HEADERS} if tab.get('complexity') else HEADERS
    header=lambda c:names.get(c,c.replace('_',' ').capitalize())
    parts=[f"**{key}. {tab['title']}**\n", (tab['note'] or 'Frozen evidence by the row identifiers shown.')+'\n',
           '| '+' | '.join(header(c) for c in cols)+' |','| '+' | '.join('---' for _ in cols)+' |']
    for row in rows[:cap]:
        parts.append('| '+' | '.join(escape(display(row,c,tab)) for c in cols)+' |')
    original=', '.join(sorted({Path(p).name for p in tab['source_paths'] if '/M11_TEST/report/' in p}))
    parts.append(f"\n[Full {key} CSV]({tab['path']}) · {len(rows):,} records · [Source registry](data/source_provenance.json)."+
                 (f' Original M11 evidence: {original}.' if original else '')+
                 (f' Preview shows the first {cap} records.' if cap<len(rows) else ''))
    return '\n\n'+'\n'.join(parts)+'\n\n'

def complexity_values(text):
    """Fill {{cx:METHOD/COMPONENT/FIELD/FORMAT}} and {{cxr:...}} (ratio to the detector) from the registry."""
    cx=load('complexity/complexity_results.json')
    rows={(r['method_id'],r['component_id']):r for r in cx['rows']+cx['training_only_rows']}
    detector=rows['SHARED','resnet18_detector']
    validation=load('complexity/audit/COMPLEXITY_VALIDATION.json')
    assert validation['status']=='PASS' and cx['status']=='PROFILED'
    def value(m):
        kind,(method,component,field,spec)=m.group(1),m.group(2).split('/')
        v=rows[method,component][field]
        if kind=='cxr':
            v=v/detector[field]
        return format(v,spec)
    text=re.sub(r'\{\{(cxr?):([^}]+)\}\}',value,text)
    return text.replace('{{cx_validation}}',f"{validation['checks_passed']}/{validation['checks_total']}")

def content(write_provenance=False):
    d=load('data/report_data.json')
    p=load('data/source_provenance.json')
    tables=load('tables/table_manifest.json')
    figures=load('figures/figure_manifest.json')
    g={r['method']:r for r in d['summary']}
    group=sorted((r for r in d['summary'] if r['method'] not in ('E00','E06b')),key=lambda r:r['ACER_mean'])
    assert [r['method'] for r in group]==['E06c','E02','E01','E03','E05','E04']
    assert max(group,key=lambda r:r['AUC_mean'])['method']=='E01'
    fmt=lambda m,k='ACER':f"{100*g[m][k+'_mean']:.3f}%"
    headlines=(f"Common-track mean video ACER was lowest for E06c ({fmt('E06c')}), followed by E02 ({fmt('E02')}) and "
               f"E01 ({fmt('E01')}). The E00 mean was {fmt('E00')}. E04, the controlled adaptation, had the highest common-track mean "
               f"({fmt('E04')}). E01 had the highest common-track mean AUC ({fmt('E01','AUC')}).")
    comparison=[]
    for r in d['delta']:
        method=r['method']
        rows=[(v['ACER'],next(z['ACER'] for z in d['video'] if z['method']=='E00' and z['seed']==v['seed']))
              for v in d['video'] if v['method']==method]
        comparison.append(f"{method} had lower ACER at {sum(a<b for a,b in rows)}/3 matched seeds. "
                          f"The mean change was {r['delta_ACER_pp']:+.3f} percentage points.")
    text=(OUT/'methods/report_narrative.md').read_text()
    text=text.replace('{{headlines}}',headlines).replace('{{comparisons}}',' '.join(comparison))
    text=complexity_values(text)
    text=text.replace('{{missing}}','\n'.join(f'- **{k}.** {v}' for k,v in d['missing']))
    equations=[]
    def eq(m):
        src,formula=m.group(1),m.group(2).strip()
        number=len(equations)+1
        equations.append({'number':number,'source':src.split('#')[0],'locator':src.partition('#')[2],'latex':formula})
        return '\n$$'+formula+f'\\qquad ({number})'+'$$\n'
    text=re.sub(r'^@eq ([^|]+)\|(.+)$',eq,text,flags=re.M)
    def fblock(m):
        key=m.group(1)
        marker=figures[key]
        caption=f"{key}. {marker['title']}. {marker['caption']} Source tables {' and '.join(marker['tables'])}."
        return f"\n\n![{caption}]({marker['files']['png']})\n\n"
    text=re.sub(r'\{\{(F\d+)\}\}',fblock,text)
    text=re.sub(r'\{\{(T\d+)\}\}',lambda m:report_table(m.group(1),tables[m.group(1)]),text)
    if write_provenance:
        p['figures']=figures
        p['equations']=equations
        p['claims']={k:{'sources':sorted({s for t in ts for s in tables[t]['source_paths']}),'tables':ts,'record_identity':rec}
                     for k,ts,rec in [
          ('Track-A ACER and AUC ordering and real-only contrasts',['T12','T13','T20'],'E00 and Track A, three seeds'),
          ('VAL saturation and operating thresholds',['T10','T11'],'selected epoch and VAL ACER'),
          ('Population and threshold error resolution',['T01','T13'],'TEST cohort and pooled confusion counts'),
          ('Dataset and attack-specific observations',['T16','T17','T18','T28'],'dataset and attack class rows'),
          ('Per-seed interval overlap',['T15'],'ACER and AUC interval rows'),
          ('PCGAN seed 1337 near-collapse',['T07','T13'],'E05 seed 1337 statistics and error counts'),
          ('Cross-track limitations',['T21','T23'],'A01 and M12 limitations'),
          ('Frame differences and external validity',['T19','T23'],'R4 and M12 limitations')]}
        p['methods']={r['method']:{
          'name':r['name'],'official_repo':r['official_repo'],'pinned_commit':r['pinned_commit'],
          'sections':f"Chapter 5, {r['method']}",
          'sources':['third_party/registry.yaml','third_party/source_pins.json']+
              [s for s in p['sources'] if s.startswith('configs/methods/'+r['method'].lower()+'_')]+
              (['configs/frozen/downstream_resnet18.yaml'] if r['method']=='E00' else []),
          'snapshot_commit':BASE} for r in d['methods']}
        (OUT/'data/source_provenance.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
        registry=['# Method source registry','',f'Source snapshot: {BASE}. See Chapter 5 for methods and Chapter 19 for primary references.','']
        for k,m in p['methods'].items():
            registry.extend([f"## {k} · {m['name']}",'']+[f"- {s}" for s in m['sources']]+[''])
            if m['official_repo']:
                registry.extend([f"- Pinned upstream source: {m['official_repo']} at {m['pinned_commit']}",''])
        (OUT/'methods/method_source_registry.md').write_text('\n'.join(registry))
        method_text=text.split('# 5. Previous-Work Methodological Review',1)[1].split('# 6. Generator Training',1)[0].split('**T03.',1)[0]
        for part in re.split(r'(?=^## E)',method_text,flags=re.M)[1:]:
            method=part.split()[1]
            (OUT/f'methods/method_analysis/{method}.md').write_text(part.strip()+'\n')
    return f'---\ntitle: "{TITLE}"\nsubtitle: "{SUBTITLE}"\nlang: en\n---\n\n'+text
