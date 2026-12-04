"""Independently compare rendered cells, source outputs, and document structure."""
import csv
import hashlib
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

from lxml import etree, html
from openpyxl import load_workbook
from PIL import Image

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[2]
A='outputs/audit/'
M=A+'M11_TEST/'
BASE='bec9331b68eb204983f6d2b7b81257cd6ae5d741'
DOC='Previous_Work_Complete_Report'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'm':'http://schemas.openxmlformats.org/officeDocument/2006/math',
    'wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
    'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}

def read(rel):
    return json.loads((OUT/rel).read_text())

def rawcsv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,d):
    (OUT/path).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def assert_close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-14),(a,b)

def verify():
    p=read('data/source_provenance.json')
    d=read('data/report_data.json')
    manifest=read('tables/table_manifest.json')
    figures=read('figures/figure_manifest.json')
    freeze=json.loads((ROOT/M/'M11_TEST_EVALUATION_CLOSURE.json').read_text())
    matrix=json.loads((ROOT/A/'M10_TRAIN_VAL_MATRIX_CLOSURE.json').read_text())
    source_metrics=rawcsv(OUT/'data/all_verified_metrics.csv')
    records={(x['group'],x['seed']):x for x in freeze['runs']}
    assert set(records)=={(m,s) for m in ('E00','E01','E02','E03','E04','E05','E06b','E06c') for s in (42,1337,2026)}
    assert len(d['detector'])==24 and len(d['banks'])==21 and len(d['generators'])==15
    assert len({(r['method'],r['seed']) for r in d['detector']})==24
    assert len({(r['method'],r['seed'],r['level'],r['stratum'],r['metric']) for r in source_metrics})==len(source_metrics)
    t=[r for r in source_metrics if r['level']=='video']
    published=rawcsv(ROOT/M/'report/T06_per_run_video_metrics_exact.csv')
    assert len(t)==len(published)==240
    tests=0
    for v in published:
        u=next(x for x in t if x['method']==v['method_id'] and x['seed']==v['seed'] and x['metric']==v['metric'])
        rec=records[u['method'],int(u['seed'])]
        assert rec['track_id']==u['track']==v['track_id']
        assert rec['checkpoint_file_sha256']==v['checkpoint_file_sha256']
        assert rec['frozen_val_threshold_hex']==v['threshold_hex']
        assert Fraction(u['exact'])==Fraction(v['exact'])
        assert_close(u['value'],v['value'])
        tests+=1
    evaluations={}
    for x in source_metrics:
        key=(x['method'],int(x['seed']))
        if key not in evaluations:
            source=ROOT/x['source']
            assert digest(source)==records[key]['evaluation_sha256']
            evaluations[key]=json.loads(source.read_text())
        e=evaluations[key]
        if x['level'] in ('frame','video'):
            metric=e[x['level']+'_level'][x['metric']]
        elif x['level']=='video_dataset':
            metric=e['dataset_wise'][x['stratum']][x['metric']]
        else:
            attack_key='attack_macro' if x['level']=='attack_macro_apcer' else 'attack_raw'
            metric=next(r[x['metric']] for r in e[x['level']]['rows'] if r[attack_key]==x['stratum'])
        assert x['exact']==metric['exact']
        assert_close(x['value'],metric['float'])
        tests+=1
    for record in matrix['runs']:
        key=(record['group'],record['seed'])
        e=evaluations[key]
        saved=records[key]
        counts=e['video_level']['counts']
        npos,nneg=counts['n_spoof'],counts['n_live']
        fn,fp=counts['spoof_pred_live'],counts['live_pred_spoof']
        assert (npos,nneg)==(230,149)
        ap,bp=Fraction(fn,npos),Fraction(fp,nneg)
        acer=(ap+bp)/2
        tp,tn=npos-fn,nneg-fp
        for field,expected in [('APCER',ap),('BPCER',bp),('ACER',acer),('balanced_accuracy',1-acer),
                               ('accuracy',Fraction(tp+tn,npos+nneg)),('F1_spoof',Fraction(2*tp,2*tp+fn+fp))]:
            assert Fraction(e['video_level'][field]['exact'])==expected
            tests+=1
        assert record['checkpoint_file_sha256']==saved['checkpoint_file_sha256']
        assert record['frozen_val_threshold_hex']==saved['frozen_val_threshold_hex']==e['threshold_hex']
    for row in d['detector']:
        host=next((ROOT/A/f"M10_RUNS/{row['method']}_seed{row['seed']}/evidence/host").glob('*.vram.tsv'))
        peak=max(map(int,re.findall(r'(?m)^[^\\\t]+(?:\\t|\t)(\d+)(?:\\t|\t)',host.read_text())))
        assert row['peak_sampled_process_vram_mib']==peak
        tests+=1
    for row in d['summary']:
        extracted=[x for x in published if x['method_id']==row['method']]
        for metric in set(x['metric'] for x in extracted):
            vals=[float(Fraction(x['exact'])) for x in extracted if x['metric']==metric]
            assert len(vals)==3
            assert_close(mean(vals),row[metric+'_mean'])
            assert_close(stdev(vals),row[metric+'_sd'])
            tests+=2
    for r in d['ci']:
        assert 0<=r['ci95_lower']<=r['ci95_upper']<=1
        assert r['n_resamples']==r['valid_replicates']==10000 and r['undefined_replicates']==0
    for seed in (42,1337,2026):
        cis=[r for r in d['ci'] if r['metric']=='ACER' and r['seed']==seed and r['method_id']!='E06b']
        assert len(cis)==7 and max(x['ci95_lower'] for x in cis)<=min(x['ci95_upper'] for x in cis)
    assert sum(row['ACER']==0 for row in d['val'])==6
    assert sorted({x['method'] for x in d['delta']})==['E01','E02','E03','E04','E05','E06c']
    assert all(x['track']=='B_NATIVE_FULL_SECONDARY' for x in d['video'] if x['method']=='E06b')
    assert all(x['track']=='A_FAIR_COMMON_IDENTITY_FREE' for x in d['video'] if x['method'] not in ('E00','E06b'))
    assert figures['F11']['tables']==['T12']
    assert set(p['figures'])==set(figures)
    assert set(p['tables'])==set(manifest)
    cx_sources=p['complexity_sources']
    for path,info in cx_sources.items():
        assert digest(ROOT/path)==info['sha256'],path
        assert path.startswith('outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/') and path not in p['sources']
    cx_tables={k for k,v in manifest.items() if v.get('complexity')}
    assert cx_tables=={f'T{i}' for i in range(35,42)}
    for key,entry in [*manifest.items(),*figures.items()]:
        allowed=cx_sources if key in cx_tables or int(key[1:])>=32 and key.startswith('F') else p['sources']
        assert entry['source_paths'] and all(x in allowed for x in entry['source_paths']),key
    assert all(x['source'] in p['sources'] or x['source'] in cx_sources for x in p['equations'])
    cx_equations=[x for x in p['equations'] if x['source'] in cx_sources]
    assert len(cx_equations)==9 and min(x['number'] for x in cx_equations)==29
    cx_validation=json.loads((OUT/'complexity/audit/COMPLEXITY_VALIDATION.json').read_text())
    assert cx_validation['status']=='PASS' and cx_validation['checks_passed']==cx_validation['checks_total']
    assert all(set(x['sources'])<=p['sources'].keys() for x in p['claims'].values())
    assert all(set(x['sources'])<=p['sources'].keys() for x in p['methods'].values())
    for path,info in p['sources'].items():
        assert digest(ROOT/path)==info['sha256'],path
        assert info['snapshot_commit']==BASE
    for x in p['archive']:
        assert digest(OUT/x['copy'])==digest(ROOT/x['source'])==x['sha256']
    changed=subprocess.check_output(['git','diff','--name-only',BASE],cwd=ROOT,text=True).splitlines()
    assert all((ROOT/x).is_relative_to(OUT) for x in changed),changed

    html_tree=html.parse(str(OUT/(DOC+'.html')))
    h=[' '.join(x.text_content().split()) for x in html_tree.xpath('//main/h1')]
    assert len(h)==21 and len(html_tree.xpath('//nav//a'))==21
    assert h[-1]=='21. Hardware-Independent Computational Complexity Analysis'
    assert not html_tree.xpath('//script|//iframe|//link[@rel="stylesheet"]')
    for url in html_tree.xpath('//img/@src|//source/@src'):
        assert (OUT/url).is_file() and '://' not in url,url
    assert len(html_tree.xpath('//img'))==len(figures)
    assert len(html_tree.xpath('//*[local-name()="math" and @display="block"]'))==len(p['equations'])
    with ZipFile(OUT/(DOC+'.docx')) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name.endswith(('.xml','.rels')):
                etree.fromstring(z.read(name))
        doc=etree.fromstring(z.read('word/document.xml'))
        document_images={hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist() if name.startswith('word/media/')}
    xt=lambda path:doc.xpath(path,namespaces=NS)
    body_text=' '.join(xt('//w:body//w:t/text()'))
    headings=[''.join(q.xpath('.//w:t/text()',namespaces=NS)) for q in xt('//w:p[w:pPr/w:pStyle[@w:val="Heading1"]]')]
    assert h==headings,(h,headings)
    omml=xt('//m:oMathPara/m:oMath')
    assert len(omml)==len(p['equations']),len(omml)
    assert len(xt('//m:f'))>=15
    assert len(xt('//m:nary'))>=4
    assert len(xt('//w:drawing'))==len(figures)
    assert any('TOC' in v for v in xt('//w:instrText/text()'))
    assert len(xt('//w:sdtContent//w:hyperlink[@w:anchor]'))==21
    assert xt('//w:sectPr/w:pgSz[@w:orient="landscape"]')
    assert len(xt('//w:trPr/w:tblHeader'))==len(manifest)
    html_fig={x.text_content().split('.')[0]:x.text_content() for x in html_tree.xpath('//figcaption')}
    assert set(html_fig)==set(figures)
    for key,x in figures.items():
        assert key+'.' in body_text
        assert digest(OUT/x['files']['png']) in document_images
        png=OUT/x['files']['png']
        with Image.open(png) as im:
            assert min(im.info['dpi'])>=299.9 and min(im.size)>450
            im.verify()
        assert etree.parse(str(OUT/x['files']['svg'])).getroot().tag.endswith('svg')

    actual_html=[[[' '.join(c.text_content().split()) for c in row.xpath('./th|./td')] for row in tab.xpath('.//tr')]
                 for tab in html_tree.xpath('//main//table')]
    actual_doc=[[[' '.join(''.join(c.xpath('.//w:t/text()',namespaces=NS)).split())
                  for c in row.xpath('./w:tc',namespaces=NS)]
                 for row in tab.xpath('./w:tr',namespaces=NS)] for tab in xt('//w:body/w:tbl')]
    assert len(actual_html)==len(actual_doc)==len(manifest)
    assert actual_html==actual_doc,'Rendered HTML and DOCX cells disagree'
    keys=[p.text_content().split('.')[0] for p in html_tree.xpath('//main//p[strong]') if re.match(r'^T\d\d\.',p.text_content())]
    assert len(keys)==len(manifest) and set(keys)==set(manifest)
    cells=0
    for key,rendered in zip(keys,actual_html):
        spec=manifest[key]
        rows=rawcsv(OUT/spec['path'])
        for expected,selected in zip(rows,rendered[1:]):
            for column,value in zip(spec['columns'],selected):
                if column in spec['stats']:
                    assert value==' ± '.join(f'{100*float(expected[column+s]):.3f}' for s in ('_mean','_sd'))
                    cells+=1
                elif column in spec['percent'] and expected.get(column) not in ('','NOT RECORDED'):
                    assert value==f'{100*float(expected[column]):.3f}',(key,column,value)
                    cells+=1
    cx=json.loads((OUT/'complexity/complexity_results.json').read_text())
    t35=actual_html[keys.index('T35')]
    assert len(t35)==len(cx['rows'])+1
    na=lambda v,scale:'N/A' if v is None else f'{v/scale:.3f}'
    for r,cells_ in zip(cx['rows'],t35[1:]):
        expected=[na(r['params_total'],1e6),na(r['params_trainable'],1e6),na(r['macs'],1e9),na(r['flops'],1e9),
                  na(r['fp32_bytes'],1e6),na(r['fp16_bytes'],1e6)]
        assert cells_[2:8]==expected,(r['component_id'],cells_,expected)
        assert (cells_[8]=='Full forward')==(r['coverage_status']=='FULL_FORWARD')
        if r['macs'] is None:
            assert cells_[4]==cells_[5]=='N/A'
        cells+=6
    t36=actual_html[keys.index('T36')]
    for r,cells_ in zip(cx['rows'],t36[1:]):
        for column,value in zip(['params_total','params_trainable','buffers_numel','macs','flops'],cells_[2:7]):
            assert value==('N/A' if r[column] is None else f'{r[column]:,}'),(r['component_id'],column,value)
            cells+=1
    wb=load_workbook(OUT/'tables/xlsx/Previous_Work_Verified_Tables.xlsx',read_only=True)
    for sheet in wb:
        key=sheet.title.split()[0]
        assert sheet.max_row==manifest[key]['rows']+1
    wb.close()
    wb=load_workbook(OUT/'tables/xlsx/Previous_Work_Verified_Tables.xlsx')
    sheet=next(s for s in wb if s.title.startswith('T36 '))
    header=[c.value for c in sheet[1]]
    macs=[r[header.index('macs')] for r in sheet.iter_rows(min_row=2)]
    assert [c.value if c.value!='N/A' else None for c in macs]==[r['macs'] for r in cx['rows']]
    assert all(c.number_format=='#,##0' for c in macs if isinstance(c.value,int))
    stats={'status':'PASS','detectors':len(d['detector']),'generator_runs':len(d['generators']),'banks':len(d['banks']),
           'exact_metric_records':len(source_metrics),'numerical_source_comparisons':tests,'rounded_cells_compared':cells,
           'rendered_table_cells_equal':sum(len(row) for table in actual_html for row in table),'chapters':len(h),
           'display_omml_equations':len(omml),'inline_and_display_omml_objects':len(xt('//m:oMath')),
           'tables':len(manifest),'figures_png_and_svg':len(figures),'source_hash_checks':len(p['sources']),
           'archive_hash_matches':len(p['archive']),'complexity_source_hash_checks':len(cx_sources),
           'complexity_validation_checks':cx_validation['checks_passed'],'original_paper_references':6,'test_training_or_inference_operations':0}
    dump('audit/numerical_consistency.json',stats)
    log=['# Independent automated report validation','','**PASS**','']
    for key,value in stats.items():
        if key!='status':
            log.append(f"- {key.replace('_',' ').capitalize()}**:** {value:,}")
    log.extend(['','The validator reads frozen aggregate records independently of the report generators. It verifies rational values, confusion-count identities, per-seed threshold and checkpoint identity, sample SD, source and archive hashes, cross-format table cells, editable OMML objects, figure payloads, offline dependencies and workbook row counts.','',
                'All tracked paths outside the report directory agree with the frozen starting commit. No experiment entry point is imported or invoked. The reporting scripts use existing aggregate outputs and avoid per-video predictions, checkpoint tensors and face data.','',
                'The visual QA record is in audit/validation_logs. Source fields that could not be established are indexed in data/missing_data_registry.csv.'])
    (OUT/'audit/REPORT_VALIDATION.md').write_text('\n'.join(log)+'\n')
    digest_path='audit/report_file_hashes.json'
    dump(digest_path,{str(x.relative_to(OUT)):digest(x) for x in sorted(OUT.rglob('*'))
                      if x.is_file() and str(x.relative_to(OUT))!=digest_path and '__pycache__' not in x.parts})
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    verify()
