"""Collect frozen aggregate evidence. No runtime experiment imports."""
import csv
csv.field_size_limit(20_000_000)
import hashlib
import json
import re
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from fractions import Fraction

import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
A = 'outputs/audit/'
M = A + 'M11_TEST/'
R = M + 'report/'
P = A + 'PREVIOUS_WORK_RESULTS_AUDIT/'
BASE = 'bec9331b68eb204983f6d2b7b81257cd6ae5d741'
NAMES = dict(zip(('E00','E01','E02','E03','E04','E05','E06c','E06b'),
                 ('Real-only','FAS-Aug','FreqSub','STDN','Physics-STD · CONTROLLED_ADAPTATION','PCGAN','DSDG-BIN-IDFREE','DSDG-NATIVE')))
SEEDS = (42,1337,2026)
PRIMARY = ['ACER','APCER','BPCER','EER','AUC']
EXTRA = ['accuracy','balanced_accuracy','F1_spoof','TPR@FPR=1%','TPR@FPR=5%']
FRAME = PRIMARY + EXTRA[:3]
NR = 'NOT RECORDED'
SOURCES = {}
TABLES = {}
MISSING = []

def dump(path, data):
    (OUT/path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()

def register(path):
    path = str(path)
    if path not in SOURCES:
        f = ROOT/path
        SOURCES[path] = {'sha256':sha(f), 'snapshot_commit':BASE}
    return ROOT/path

def js(path):
    return json.loads(register(path).read_text())

def scalar(v):
    if v == '':
        return NR
    if re.fullmatch(r'-?(0|[1-9][0-9]*)',v):
        return int(v)
    if re.fullmatch(r'-?[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?|-?[0-9]+[eE][+-]?[0-9]+',v):
        return float(v)
    return v

def readcsv(path):
    with register(path).open(newline='') as f:
        return [{k:scalar(v) for k,v in row.items()} for row in csv.DictReader(f)]

def flat(d, prefix=''):
    for k,v in d.items():
        label = prefix+k
        if isinstance(v,dict):
            yield from flat(v,label+'.')
        elif isinstance(v,list):
            encoded = json.dumps(v,ensure_ascii=False)
            yield label, encoded if len(encoded) < 30000 else f'See source record ({len(v)} list entries)'
        else:
            yield label,v if v is not None else NR

def writecsv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return fields

def table(i, title, rows, paths, columns=None, info='', percent=(), stats=()):
    key=f'T{i:02}'
    dest=f'tables/csv/{key}.csv'
    fields=writecsv(dest,rows)
    TABLES[key] = dict(title=title, path=dest, rows=len(rows), columns=columns or list(fields),
                      source_paths=list(dict.fromkeys(paths)), note=info, percent=list(percent), stats=list(stats))

def stats_rows(rows, by, metrics):
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in by)].append(row)
    result=[]
    for key, group in grouped.items():
        out=dict(zip(by,key))
        for metric in metrics:
            xs=[r[metric] for r in group]
            assert len(xs)==3
            out[metric+'_mean']=mean(xs)
            out[metric+'_sd']=stdev(xs)
        result.append(out)
    return result

def metric_rows(out, ids, values, source):
    for k,v in values.items():
        if isinstance(v,dict) and 'exact' in v:
            out.append(dict(ids,metric=k,value=v['float'],exact=v['exact'],source=source))

def collect():
    # Inventory tracked scientific source paths before reading result records.
    tracked=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE],cwd=ROOT,text=True).splitlines()
    inventory=[p for p in tracked if p.startswith((A,'configs/','docs/spec/','methods/','gpatbench/downstream/','third_party/','environments/','manifests/'))]
    (OUT/'data/source_inventory.txt').write_text('\n'.join(inventory)+'\n')
    m10=A+'M10_TRAIN_VAL_MATRIX_CLOSURE.json'
    m11=M+'M11_TEST_EVALUATION_CLOSURE.json'
    m12=A+'M12_ANALYSIS/M12_RESULT_SUMMARY_MANIFEST.json'
    c10,c11,c12=map(js,(m10,m11,m12))
    assert c10['runs_completed_and_audited']==24 and not c10['test_accessed']
    assert c11['status']=='M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED'
    for path in [A+'M10_TRAIN_VAL_MATRIX_CLOSURE_SHA256.txt',M+'M11_TEST_EVALUATION_CLOSURE_SHA256.txt',A+'M12_ANALYSIS/M12_EVIDENCE_SHA256.txt']:
        for line in register(path).read_text().splitlines():
            digest,rel=line.split(maxsplit=1)
            assert sha(register(rel))==digest,rel
    for name,digest in c11['report']['outputs_sha256'].items():
        assert sha(register(R+name))==digest,name
    backup=A+'M11_TEST_BACKUP/M11_TEST_OUTPUT_BACKUP.json'
    a12=A+'M12_ANALYSIS/M12_INDEPENDENT_AUDIT.json'
    assert js(backup)['status']=='M11_TEST_OUTPUT_BACKUP_VERIFIED'
    assert 'PASS' in js(a12)['status']
    audit_paths=[backup,a12]
    register(R+'REPORT_MANIFEST.json')
    for path in [M+'M11_TEST_OUTPUT_AUDIT_FULL.json',M+'M11_TEST_OUTPUT_AUDIT_RUNS.json',A+'M11_TEST_BACKUP/M11_TEST_OUTPUT_BACKUP_REVERIFICATION.json']:
        audit_paths.append(path)
        assert js(path)['status']=='PASS',path
    archive=[]
    for p in inventory:
        draft=bool(re.search(r'(/[^/]*M12_GPAT_.*DRAFT.md$|/gpat_(m12_design_freeze|future_evaluation_authority).DRAFT.yaml$)',p))
        if p.startswith(A+'M12_ANALYSIS/') or draft:
            f=register(p)
            dest='claude_m12_analysis/'+('drafts_not_approved/' if draft else '')+f.name
            shutil.copyfile(f,OUT/dest)
            archive.append(dict(source=p,copy=dest,sha256=sha(f)))
    (OUT/'claude_m12_analysis/README.md').write_text('# M12 previous-work analysis archive\n\n'
         '**GPAT DESIGN DRAFT — NOT OWNER APPROVED**\n\n**GPAT FUTURE EVALUATION AUTHORITY DRAFT — NOT ACTIVE**\n\n'
         'The filenames identify the results narrative, source manifest, result tables, scientific limitations, '
         'contamination assessment, milestone summary, integrity ledger, independent audit and inactive drafts.\n\n'+
         '\n'.join(f"- [{Path(x['copy']).name}]({x['copy'].split('/',1)[1]}) · `{x['sha256']}` · `{x['source']}`" for x in archive)+'\n')
    split=A+'M3_SPLIT_COUNTS.csv'
    dataset=readcsv(split)
    assert sum(x['usable_samples'] for x in dataset if x['split']=='TEST')==3027
    table(1,'Dataset and canonical split accounting',dataset,[split,A+'M3_SPLIT_REPORT.md'],
          list(dataset[0])[:7], 'Allocation groups are subjects for CASIA-FASD and MSU-MFSD, and content groups for SiW-Mv2. Samples are usable frames.')
    registry='third_party/registry.yaml'
    items={x['method_id']:x for x in yaml.safe_load(register(registry).read_text())['methods']}
    status={x['experiment_id']:x for x in readcsv(A+'method_status.csv')}
    for record in c10['training_configuration'].values():
        if 'path' in record and 'sha256' in record:
            assert sha(register(record['path']))==record['sha256'],record['path']
    c10run={(x['group'],x['seed']):x for x in c10['runs']}
    c11run={(x['group'],x['seed']):x for x in c11['runs']}
    methods=[]; arguments=[]; configs=[]; generators=[]; banks=[]; quality=[]; histories=[]; genhistory=[]; runs=[]
    val=[]; selection=[]; video=[]; frame=[]; datawise=[]; attacks=[]; raw=[]; metrics=[]; audit=[]; evalpaths=[]; genpaths=[]; bankpaths=[]; detectorpaths=[]; ghpaths=[]; completion=[]
    for method,name in NAMES.items():
        item=items['E06a' if method=='E06c' else method]
        track=c11run[method,42]['track_id']
        methods.append(dict(method=method,name=name,track=track,role=item['role'],paper=item.get('paper'),official_repo=item.get('official_repo'),pinned_commit=item.get('pinned_commit')))
        descriptions={
           'E00':'Real TRAIN only. No generator, bank or augmentation by synthetic spoofs.',
           'E01':'Pinned artifact operators with benchmark pair order, seed and label policy.',
           'E02':'Controlled FFT substitution defined by the benchmark and Amendment A2.',
           'E03':'Pinned TensorFlow generator graph with benchmark feed and seed controls.',
           'E04':'CONTROLLED_ADAPTATION with owner-resolved geometry, training graph and export.',
           'E05':'Controlled PCGAN architecture and blur resolution. Retained RAW-MATCHED.',
           'E06b':'Native same-subject pairing, attack supervision and identity pair loss.',
           'E06c':'Binary supervision and common identity-free pairing. Pair loss weight zero.'}
        arguments.append(dict(method=method,reference=item.get('paper') or 'N/A',implementation=descriptions[method]))
        if method!='E00':
            cp=next(p for p in inventory if p.startswith('configs/methods/'+method.lower()+'_'))
            conf=yaml.safe_load(register(cp).read_text())
            for group in ('training','optimizer','losses','generation','checkpoint'):
                if group in conf:
                    values=conf[group]
                    for k,v in flat(values if isinstance(values,dict) else {group:values}):
                        configs.append(dict(method=method,section=group,parameter=k,value=v,source=cp))
            genpaths.append(cp)
        if method in ('E03','E04','E05','E06b','E06c'):
            final=A+method.upper()+'_THREE_SEED_FINAL_CHECKPOINTS.csv'
            finals={r['seed']:r for r in readcsv(final)}
            genpaths.append(final)
        for seed in SEEDS:
            ident=dict(method=method,seed=seed,track=track)
            token=f'{method}_seed{seed}'
            if method in ('E03','E04','E05','E06b','E06c'):
                g=A+f'{method.upper()}_SEED{seed}_COMPLETION.json'
                d=js(g)
                genpaths.append(g)
                completion.append(dict(ident,source=g,**dict(flat(d))))
                checkpoints=finals[seed]
                hashes='; '.join(str(v) for k,v in checkpoints.items() if k.startswith('final') and k.endswith('sha256'))
                telemetry=dict(flat(d))
                recorded=[v for k,v in telemetry.items() if k.endswith('.training_duration_seconds') and isinstance(v,(float,int))]
                peak=[v for k,v in telemetry.items() if k.endswith('.peak_vram_bytes') and isinstance(v,(float,int))]
                tf_peak=d.get('collected',{}).get('metrics',{}).get('gpu_memory_max_bytes',NR)
                runtime=d.get('training_duration_seconds',d.get('wall_seconds',next(iter(recorded),None)))
                if not isinstance(runtime,(float,int)) and d.get('start_utc') and d.get('end_utc'):
                    runtime=(datetime.fromisoformat(d['end_utc'])-datetime.fromisoformat(d['start_utc'])).total_seconds()
                generators.append(dict(ident,status=d['status'],terminal_step=next((checkpoints[k] for k in ['final_global_step','final_global_iteration','global_step'] if k in checkpoints),4000 if method=='E05' else NR),seconds=runtime if isinstance(runtime,(float,int)) else NR,checkpoint_hashes=hashes,recorded_peak_gpu_bytes=next(iter(peak),tf_peak),
                                       peak_gpu_scope='Framework memory maximum' if method in ('E03','E04') else 'Recorded peak VRAM',source=g))
                if method=='E04':
                    blocks=d['collected']['metrics']['block_summary']
                    assert len(blocks)==100 and sum(b['iterations'] for b in blocks)==150000
                    ghpaths.append(g)
                    genhistory.extend(dict(ident,source=g,bin_end_iteration=v['first_iteration']+v['iterations']-1,
                                           **dict(flat(v))) for v in blocks)
                curve=P+'curves/'+token+'_curve.csv'
                if (ROOT/curve).exists():
                    ghpaths.append(curve)
                    genhistory.extend(dict(ident,source=curve,**v) for v in readcsv(curve))
            if method!='E00':
                bp=A+(f'{method}_PRODUCTION_BANK_SEED{seed}.json' if method in ('E01','E02') else f'LEARNED_BANK_PRODUCTION_{method}_SEED{seed}.json')
                b=js(bp)
                bankpaths.append(bp)
                embedded=b.get('bank',{})
                rows=b.get('output_count',embedded.get('outputs'))
                assert rows==8838 and b.get('failure_count',embedded.get('failures'))==0
                banks.append(dict(ident,images=rows,expected=8838,failures=0,status=b['status'],
                                  manifest=b.get('bank_manifest_sha256',embedded.get('manifest_sha256')),source=bp,
                                  elapsed_seconds=b.get('generation_wall_time_seconds',b.get('window',{}).get('wall_time_seconds',NR)),
                                  pair_lineage='Stream index' if method.startswith('E06') else 'Frozen TRAIN pair ID',
                                  output_digest=b.get('pair_output_sha_digest',embedded.get('output_sha256_list_sha256',NR)),
                                  manifest_evidence=embedded.get('manifest_evidence',NR)))
                s7=A+(f'{method}_PRODUCTION_FAMILY_CLOSURE.json' if method in ('E01','E02') else f'LEARNED_BANK_S7_{method}.json')
                s=js(s7)
                q=b.get('descriptive_statistics',{})
                quality.append(dict(ident,S7=s.get('status',s.get('label',NR)),median_pixel_SD=q.get('per_image_std',{}).get('median',NR),
                                    median_pixel_mean=q.get('per_image_mean',{}).get('median',NR),
                                    **dict(flat(q or {k:v for k,v in b.items() if k.startswith(('e01_','e02_','duplicate_'))})),
                                    **dict(flat({k:v for k,v in b.get('raw_output_observation',{}).items() if k not in ('note','widest_raw_range_rows')})),
                                    audit_replay_rows=b.get('audit_replay',{}).get('rows_replayed',NR),
                                    audit_replay_ok=b.get('audit_replay',{}).get('ok',NR),S7_source=s7,source=bp))
                bankpaths.append(s7)
            u,w=c10run[method,seed],c11run[method,seed]
            ep=A+f'M10_RUNS/{token}/evidence/detector/'
            det=js(ep+'detector.json')
            history=js(ep+'epochs.json')
            detectorpaths.extend([ep+'detector.json',ep+'epochs.json',u['audit_record']])
            assert sha(register(u['audit_record']))==u['audit_record_sha256']
            assert len(history)==40 and det['total_steps']==7000
            assert det['optimizer_steps_applied']+det['optimizer_steps_skipped']==7000
            assert u['checkpoint_file_sha256']==w['checkpoint_file_sha256']
            assert u['frozen_val_threshold_hex']==w['frozen_val_threshold_hex']
            chosen=next(x for x in history if x['epoch']==u['selected_epoch'])
            assert chosen['threshold_hex']==w['frozen_val_threshold_hex']
            assert Fraction(chosen['val_acer'])==Fraction(u['val_acer'])
            assert Fraction(chosen['val_auc'])==Fraction(u['val_auc'])
            histories.extend(dict(ident,**dict(flat(x)),val_acer_float=float(Fraction(x['val_acer'])),val_auc_float=float(Fraction(x['val_auc']))) for x in history)
            host=next(p for p in inventory if p.startswith(A+f'M10_RUNS/{token}/evidence/host/') and p.endswith('.vram.tsv'))
            detectorpaths.append(host)
            samples=(line.replace(r'\t','\t').split('\t') for line in register(host).read_text().splitlines())
            sampled=[int(fields[1]) for fields in samples if len(fields)>2 and fields[1].strip().isdigit()]
            assert sampled,host
            drow=dict(ident,bank_seed=det['bank_seed'] if det['bank_seed'] is not None else 'N/A',epochs=det['epochs'],
                      scheduled_steps=det['total_steps'],optimizer_updates=det['optimizer_steps_applied'],amp_skips=det['optimizer_steps_skipped'],
                      seconds=det['wall_seconds'],peak_sampled_process_vram_mib=max(sampled,default=NR),audit=u['audit_gates'],run_id=u['run_id'])
            runs.append(dict(drow,detector=det,m10=u,m11=w))
            selection.append(dict(ident,epoch=u['selected_epoch'],threshold=u['frozen_val_threshold'],threshold_hex=u['frozen_val_threshold_hex'],
                                  checkpoint_sha256=u['checkpoint_file_sha256'],bank_manifest=u['synthetic_bank_manifest_sha256'] or 'N/A'))
            val.append(dict(ident,epoch=u['selected_epoch'],ACER=u['val_acer_float'],AUC=u['val_auc_float'],
                            ACER_exact=u['val_acer'],AUC_exact=u['val_auc'],EER=NR,train_loss=chosen['train_loss_mean']))
            epath=M+f'runs/{token}/evaluation.json'
            e=js(epath)
            evalpaths.append(epath)
            assert sha(register(epath))==w['evaluation_sha256']
            assert e['threshold_hex']==w['frozen_val_threshold_hex']
            for level,result,keys in [('video',video,PRIMARY+EXTRA),('frame',frame,FRAME)]:
                z=e[level+'_level']
                metric_rows(metrics,dict(ident,level=level,stratum='pooled'),z,epath)
                cnt=z['counts']
                fp,fn=cnt['live_pred_spoof'],cnt['spoof_pred_live']
                assert z['ACER']['float']==float((Fraction(fp,cnt['n_live'])+Fraction(fn,cnt['n_spoof']))/2)
                result.append(dict(ident,**{k:z[k]['float'] for k in keys},TP=cnt['n_spoof']-fn,TN=cnt['n_live']-fp,
                                   FP=fp,FN=fn,observations=cnt['n_live']+cnt['n_spoof'],threshold=e['threshold'],test_frames=w['frames'],test_videos=w['videos'],
                                   inference_seconds=w['inference_seconds'],source=epath))
            for dataset_id,x in e['dataset_wise'].items():
                ids=dict(ident,dataset=dataset_id)
                metric_rows(metrics,dict(ident,level='video_dataset',stratum=dataset_id),x,epath)
                datawise.append(dict(ids,**{k:v['float'] for k,v in x.items() if isinstance(v,dict) and 'float' in v},
                                     **x['counts'],status=x['status']))
            for key,nm,dest in [('attack_macro_apcer','attack_macro',attacks),('siwmv2_raw_type_apcer','attack_raw',raw)]:
                for x in e[key]['rows']:
                    label=x.get(nm,x.get('attack_type',x.get('raw_attack_type')))
                    if label is None:
                        label=next(v for k,v in x.items() if isinstance(v,str) and 'attack' in k)
                    metric_rows(metrics,dict(ident,level=key,stratum=label),x,epath)
                    dest.append(dict(ident,**{nm:label},APCER=x['APCER']['float'],n=x['denominator'],misses=x['numerator'],status=x.get('status',e[key]['status'])))
            audit.append(dict(ident,M10=u['status'],gates=u['audit_gates'],M11='PASS' if w['checks']['audit_pass'] else 'FAIL',
                              bank=banks[-1]['status'] if method!='E00' else 'N/A',generator=generators[-1]['status'] if method in ('E03','E04','E05','E06b','E06c') else 'N/A'))
    def report(prefix):
        return next(p for p in SOURCES if p.startswith(R+prefix) and p.endswith('.csv'))
    exact=report('T06_per_run')
    for x in readcsv(exact):
        z=next(v for v in metrics if v['method']==x['method_id'] and v['seed']==x['seed'] and v['level']=='video' and v['metric']==x['metric'])
        assert Fraction(z['exact'])==Fraction(str(x['exact'])) and abs(z['value']-x['value'])<1e-14
    summaries=stats_rows(video,['method','track'],PRIMARY+EXTRA)
    for source in [report(i) for i in ['T06_down','T06b_','T06c_','T06d_']]:
        for row in readcsv(source):
            s=next(x for x in summaries if x['method']==row['method_id'])
            assert all(abs(v-row[k])<1e-14 for k,v in s.items() if k in row and isinstance(v,float)),source
    boot=report('T06e_')
    ci=readcsv(boot)
    for x in ci:
        v=next(y for y in video if y['method']==x['method_id'] and y['seed']==x['seed'])
        assert abs(v[x['metric']]-x['point_estimate'])<1e-14
    datasets=stats_rows(datawise,['method','track','dataset'],['ACER','AUC','APCER','BPCER','accuracy','balanced_accuracy'])
    attackmean=stats_rows(attacks,['method','track','attack_macro'],['APCER'])
    rawmean=stats_rows(raw,['method','track','attack_raw'],['APCER'])
    framemean=stats_rows(frame,['method','track'],FRAME)
    for rows, prefix, stratum in [(datasets,'T14_','dataset'),(attackmean,'T13_attack','attack_macro'),(rawmean,'T13b_','attack_raw'),(framemean,'T08_',None)]:
        for line in readcsv(report(prefix)):
            x=next(x for x in rows if x['method']==line['method_id'] and (stratum is None or x[stratum]==line[stratum]))
            assert all(abs(v-line[k])<1e-14 for k,v in x.items() if isinstance(v,float) and k in line)
    base=next(x for x in summaries if x['method']=='E00')
    delta=[dict(method=x['method'],track=x['track'],delta_ACER_pp=100*(x['ACER_mean']-base['ACER_mean']),
                relative_ACER_reduction_pct=100*(base['ACER_mean']-x['ACER_mean'])/base['ACER_mean'],
                delta_AUC_pp=100*(x['AUC_mean']-base['AUC_mean'])) for x in summaries if x['method'] not in ('E00','E06b')]
    frozen='configs/frozen/downstream_resnet18.yaml'
    owner='configs/amendments/m10_resnet18_owner_decisions.yaml'
    evaluator='configs/amendments/m8_downstream_evaluator_contract.yaml'
    t08=[dict(parameter=k,value=v,source=frozen) for k,v in flat(yaml.safe_load(register(frozen).read_text()))]
    t08.extend(dict(parameter=k,value=v,source=owner) for k,v in [('scheduled_steps_per_epoch',175),('scheduled_steps',7000),('precision','Deterministic FP16 AMP')])
    t06=list(dict(x) for x in banks)
    table(2,'Method taxonomy and evaluation tracks',methods,[registry,A+'method_status.csv',m11],['method','name','track','role'])
    table(3,'Original paper and benchmark implementation',arguments,[registry,'third_party/source_pins.json']+genpaths[:0],['method','reference','implementation'])
    table(4,'Generator training and generation configuration',configs,genpaths,['method','section','parameter','value'],'Configuration fields are retained in the export. The narrative summarizes operative settings.')
    table(5,'Learned generator runs and terminal checkpoints',generators,genpaths,['method','seed','terminal_step','seconds','recorded_peak_gpu_bytes','status'],'Generator memory telemetry is framework-specific. The CSV and workbook include checkpoint hashes and the memory measurement scope.')
    table(6,'Synthetic bank counts, integrity and generation',t06,bankpaths,['method','seed','images','expected','failures','elapsed_seconds','pair_lineage'], 'Generation times are measured within the recorded production environment.')
    table(7,'Bank diagnostic statistics and reproducibility',quality,bankpaths,['method','seed','median_pixel_SD','median_pixel_mean','S7'])
    table(8,'ResNet-18 downstream hyperparameters',t08,[frozen,owner,evaluator],['parameter','value'])
    table(9,'All downstream detector runs', [{k:v for k,v in x.items() if k not in ('detector','m10','m11')} for x in runs],
          [m10]+detectorpaths,['method','seed','bank_seed','epochs','scheduled_steps','optimizer_updates','amp_skips','seconds','peak_sampled_process_vram_mib','audit'], 'Peak process VRAM is the maximum observed in samples taken at 15-second intervals.')
    table(10,'Selected checkpoints and frozen VAL thresholds',selection,[m10,m11],['method','seed','epoch','threshold','checkpoint_sha256'])
    table(11,'Selected VAL outcomes by method and seed',val,[m10]+detectorpaths,['method','seed','epoch','ACER','AUC','EER','train_loss'],percent=['ACER','AUC'])
    summarypaths=[report('T06_down'),report('T06b_')]
    table(12,'Primary TEST video metrics, mean ± sample SD',summaries,summarypaths,['method']+PRIMARY,'Three detector seeds per method. E06b is secondary.',stats=PRIMARY)
    table(13,'Primary TEST video metrics, individual runs',video,[exact]+evalpaths,['method','seed']+PRIMARY+['TP','TN','FP','FN'],percent=PRIMARY)
    table(14,'Additional TEST video classification metrics',summaries,[report('T06c_'),report('T06d_')],['method']+EXTRA,'Mean ± sample SD over three seeds. Individual results are in T13’s export.',stats=EXTRA)
    table(15,'Per-detector 95% cluster-bootstrap confidence intervals',ci,[boot],['method_id','seed','metric','point_estimate','ci95_lower','ci95_upper','valid_replicates'],
          'Intervals represent resampling uncertainty within a fixed detector and TEST cohort.',percent=['point_estimate','ci95_lower','ci95_upper'])
    table(16,'Dataset-wise video performance',datasets,[report('T14_')]+evalpaths,['method','dataset','ACER','AUC','APCER','BPCER'],'Mean ± sample SD. The global VAL threshold is used within each dataset.',stats=['ACER','AUC','APCER','BPCER'])
    for i,label,rows,key,source in [(17,'Attack macro APCER',attackmean,'attack_macro',report('T13_attack')),(18,'SiW-Mv2 14-type APCER',rawmean,'attack_raw',report('T13b_'))]:
        for x in rows:
            x['n']=(c12['population']['attack_macro_spoof_videos'] if i==17 else c12['population']['siwmv2_raw_type_spoof_videos'])[x[key]]
        table(i,label,rows,[source,m12]+evalpaths,['method',key,'n','APCER'],'Video-level mean ± sample SD, with spoof-video denominators.',stats=['APCER'])
    table(19,'Frame-level diagnostic metrics',framemean,[report('T08_')]+evalpaths,['method']+FRAME,'Mean ± sample SD. Frames within a video are correlated.',stats=FRAME)
    table(20,'Change relative to the real-only control',delta,summarypaths,['method','delta_ACER_pp','relative_ACER_reduction_pct','delta_AUC_pp'],'Delta is augmented minus reference in percentage points. Relative ACER reduction uses reference ACER as denominator.')
    cross=report('A01_')
    table(21,'E06b and E06c descriptive cross-track appendix',readcsv(cross),[cross],['seed','metric','E06b_value','E06c_value','difference_E06b_minus_E06c'],
          'Native and identity-free tracks differ jointly in pairing and supervision. Values are descriptive.',percent=['E06b_value','E06c_value','difference_E06b_minus_E06c'])
    table(22,'Experiment audit status',audit,[m10,m11]+audit_paths+bankpaths,['method','seed','M10','gates','M11','generator','bank'])
    caveats=[
        ('Population','SiW-Mv2 uses content-group separation and dominates the pooled video count. CASIA and MSU have seven and five TEST subjects.'),
        ('Threshold selection','VAL is near saturation and was used for model and threshold selection. Small changes can move the TEST operating point.'),
        ('Seed uncertainty','Three seeds couple initialization, sample order and bank choice, with two degrees of freedom for sample SD.'),
        ('E04','CONTROLLED_ADAPTATION. Geometry, normalization and clipping may affect trace structure.'),
        ('E05','Near-collapse for bank seed 1337 was disclosed and retained. The design cannot isolate its causal contribution.'),
        ('E06b','Secondary native track. Cross-track contrasts combine multiple method changes.'),
        ('Evaluation scope','RAW-MATCHED, ResNet-18, pooled split, descriptive contrasts and per-seed intervals.'),
        ('TEST exposure','Use aggregate findings descriptively. Future design selection based on this evaluated population risks contamination.')]
    caveat_paths=[A+'M12_ANALYSIS/M12_METHODOLOGICAL_LIMITATIONS.md',A+'M12_ANALYSIS/M12_TEST_CONTAMINATION_RISK_ASSESSMENT.md',m11]
    table(23,'Scientific limitations and threats to validity',[dict(topic=k,limitation=v) for k,v in caveats],caveat_paths)
    table(25,'Detector epoch histories',histories,detectorpaths,['method','seed','epoch','train_loss_mean','val_acer_float','val_auc_float'],'All 960 epoch records are exported.',percent=['val_acer_float','val_auc_float'])
    table(26,'Recorded generator aggregate histories',genhistory,ghpaths,['method','seed','source'],'Epochs for STDN and DSDG, and recorded iteration bins for Physics-STD and PCGAN. All original columns are in the export.')
    table(27,'Dataset-wise metrics by detector seed',datawise,evalpaths,['method','seed','dataset','ACER','AUC'],'Includes every saved dataset metric in the export.',percent=['ACER','AUC'])
    table(28,'Attack-category per-seed counts and rates',attacks+raw,evalpaths,['method','seed','attack_macro','attack_raw','n','misses','APCER'],'The export contains all six macros and 14 SiW-Mv2 types.',percent=['APCER'])
    table(29,'Frame-level metrics by detector seed',frame,evalpaths,['method','seed','ACER','AUC','FP','FN'],percent=['ACER','AUC'])
    table(30,'Generator completion telemetry and diagnostics',completion,genpaths,['method','seed','source'],'Full scalar completion telemetry and hashes are exported.')
    table(31,'Experiment method status ledger',list(status.values()),[A+'method_status.csv'],list(next(iter(status.values())))[:4])
    curves=readcsv(report('curves_roc'))
    table(32,'Saved aggregate ROC and DET points',curves,[report('curves_roc')],['method_id','seed','threshold','APCER','BPCER','FPR','TPR'],'Audited operating point series. All points are exported.')
    inventory_tables=[A+p for p in ['M3_DISTRIBUTION_BINARY.csv','M3_DISTRIBUTION_ATTACK_MACRO.csv','M3_DISTRIBUTION_ATTACK_RAW.csv']]
    inventory_rows=[dict(view=Path(source).stem,**r) for source in inventory_tables for r in readcsv(source)]
    clipping=[r for r in quality if r['method']=='E04']
    table(34,'E04 CONTROLLED_ADAPTATION clipping diagnostics',clipping,
          [r['source'] for r in clipping],['method','seed','rows_with_raw_min_below_0','rows_with_raw_max_above_1','raw_min_min','raw_max_max'],
          'Counts are bank rows with at least one out-of-range channel value. Upper and lower categories can overlap.')
    table(33,'Dataset label and attack inventories',inventory_rows,inventory_tables,
          ['view','dataset','category','total_videos','TRAIN_videos','VAL_videos','TEST_videos'],
          'Original M3 class and attack inventory views, in canonical videos.')
    missing=[
      ('F05 / raw E04 generator history','The committed E04 seed completion records contain 100 blocks of 1,500 iterations. The full unbinned per-iteration logs are referenced by path and SHA256 in those records.'),
      ('T05 / generator runtime and GPU memory','Timing and memory fields vary by generator and evidence family. The completion and aggregate history exports retain recorded fields.'),
      ('T06 / generation timing comparability','Recipe and learned-bank closure times use their recorded timing fields. These measures are environment-specific and do not establish comparable algorithmic throughput.'),
      ('E02 / standalone dense edit-map image','The operator retains selected blocks and summary diagnostics and explicitly excludes its in-memory dense edit mask from returned metadata.'),
      ('T07 / pixel distribution','Comparable per-image luminance summaries are reported only for records that include the corresponding descriptive statistics.'),
      ('T09 / continuous detector VRAM peak','Host records contain process VRAM samples at 15-second intervals. The instantaneous maximum between samples is unavailable.'),
      ('T11 / selected VAL EER','M10 epoch and selection records store VAL ACER and AUC. VAL EER is absent from those records.'),
      ('T01 / class-specific frame counts','M10 and M11 include pooled class-frame totals. M3 split count CSV gives per-cell class-video counts and total usable frames.'),
      ('Method reference equations','Unverified original-paper equation numbering and unreleased native E04 settings are omitted. Repository equations are attributed separately.')]
    missing.extend(c12['not_available'].items())
    writecsv('data/missing_data_registry.csv',[dict(item=k,reason=v) for k,v in missing])
    for p in ['docs/spec/spec_extracted_text.txt','docs/spec/GPAT_TransferBench_v1_0_Frozen_Specification_2026.docx',
              A+'M1_DATASET_EVIDENCE.md',A+'M2A_PREPROCESS_CONTRACT.md',A+'M3_LEAKAGE_AUDIT.json',A+'M4_PAIR_COUNTS.csv',
              'gpatbench/downstream/metrics.py','methods/fas_aug/e01.py','methods/freq_sub/e02.py',
              'methods/physics_std/trace_transfer.py','methods/physics_std/bank_adapter.py','methods/physics_std/losses.py',
              'methods/pcgan/training_losses.py','methods/pcgan/source_traceability.md','methods/dsdg/training_graph.py',
              'methods/dsdg/bank_adapter.py','tools/m10_launch_run.sh']:
        register(p)
    for p in inventory:
        if p.startswith('docs/spec/amendments/') and 'M12_GPAT' not in p:
            register(p)
    for tab in TABLES.values():
        for p in tab['source_paths']:
            register(p)
    table(24,'Source and provenance registry',
          [dict(source=k,**v) for k,v in sorted(SOURCES.items())],[m10,m11,m12],['source','sha256'],'The JSON registry maps detailed records to snapshot and digest.')
    # Complexity tables come after T24, so the frozen bec9331 source registry stays unchanged (see complexity_tables).
    from complexity_tables import add_complexity_tables
    complexity_sources=add_complexity_tables(table,TABLES)
    writecsv('data/all_verified_metrics.csv',metrics)
    dump('data/experiment_registry.json',runs)
    dump('tables/table_manifest.json',TABLES)
    dump('data/report_data.json',dict(methods=methods,dataset=dataset,generators=generators,banks=banks,quality=quality,detector=runs,
         val=val,selection=selection,video=video,frame=frame,summary=summaries,frame_summary=framemean,datasets=datasets,attack=attackmean,
         raw=rawmean,ci=ci,delta=delta,population=c12['population'],cross=readcsv(cross),missing=missing,archive=archive,metric_count=len(metrics)))
    dump('data/source_provenance.json',dict(snapshot_commit=BASE,sources=SOURCES,tables=TABLES,archive=archive,
                                            complexity_sources=complexity_sources))
    wb=Workbook()
    wb.remove(wb.active)
    for key,tab in sorted(TABLES.items()):
        sheet=wb.create_sheet((key+' '+tab['title'])[:31])
        with (OUT/tab['path']).open() as f:
            reader=csv.reader(f)
            for j,row in enumerate(reader):
                sheet.append(row if j==0 else [scalar(x) if x else None for x in row])
        sheet.freeze_panes='C2'
        sheet.auto_filter.ref=sheet.dimensions
        sheet.sheet_view.showGridLines=False
        for c in sheet[1]:
            c.fill=PatternFill('solid',fgColor='15334C')
            c.font=Font(color='FFFFFF',bold=True)
            c.alignment=Alignment(wrap_text=True)
            width=max([len(str(c.value))]+[len(str(sheet.cell(i,c.column).value or '')) for i in range(2,min(sheet.max_row,35)+1)])
            sheet.column_dimensions[get_column_letter(c.column)].width=min(max(12,width+2),55)
            if c.value in tab['percent'] or str(c.value).endswith(('_mean','_sd')) and key in ('T12','T14','T16','T17','T18','T19'):
                for cell in list(sheet.columns)[c.column-1][1:]:
                    if isinstance(cell.value,(int,float)):
                        cell.number_format='0.000%'
            elif tab.get('complexity'):
                for cell in list(sheet.columns)[c.column-1][1:]:
                    if isinstance(cell.value,int):
                        cell.number_format='#,##0'
                    elif isinstance(cell.value,float):
                        cell.number_format='#,##0.000'
    wb.save(OUT/'tables/xlsx/Previous_Work_Verified_Tables.xlsx')

if __name__=='__main__':
    collect()
