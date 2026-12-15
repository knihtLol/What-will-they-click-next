from pathlib import Path
import json, csv, statistics, textwrap
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

ROOT=Path.cwd()
summary=json.loads((ROOT/'results/tables/retailrocket_sample_pilot_summary.json').read_text())
rows=summary['results']
q23=json.loads((ROOT/'results/tables/retailrocket_sample_q2_q3_seed42.json').read_text())
q7=json.loads((ROOT/'results/tables/retailrocket_sample_leave_last_out_seed42.json').read_text())
nn=json.loads((ROOT/'results/tables/gru_nearest_neighbours_seed42.json').read_text())
exact=json.loads((ROOT/'results/tables/exact_bruteforce_1m_synthetic.json').read_text())

def fmt(v,d=4): return f'{v:.{d}f}'
label_map={'most_popular':'Most Popular','item_knn':'Item-kNN','session_knn':'Session-kNN','gru':'GRU','lstm':'LSTM','transformer':'Transformer'}
# Markdown report
md=[]
md += ['# Project 5 — What Will They Click Next?', '', '**Evidence-scoped final report | 15 December 2026**', '',
'> **Scope warning.** This report adds a measured RetailRocket pilot, not a full-dataset completion. The pilot uses a deterministic 20,000-session sample, three seeds, one CPU epoch for neural models, and the same 200 held-out queries per seed. Results must not be presented as full RetailRocket or GPU-scale findings.', '',
'## 1. Data and method', '',
'- Source: local RetailRocket `events.csv`; view events were sessionized using the project 30-minute inactivity rule.',
'- Prepared dataset observed: 831,966 sessions in the generated file. A deterministic every-41st-record sample produced 20,000 sessions, 30,561 interactions and 19,649 distinct items overall.',
'- The strict-time pilot used a 70% train / 10% validation / 20% test chronological split. The training catalog contained 14,381 items. The reported comparison evaluates the same first 200 eligible held-out queries per seed.',
'- Seeds: 42, 43, 44. Most Popular, Item-kNN, Session-kNN, GRU, LSTM and Transformer were fitted on the same training split. Neural models used one CPU epoch, 32-dimensional embeddings, batch size 128 and whole-session input.',
'- Latency is mean per-query recommendation time over the 200-query evaluation set on this CPU runtime; it is not a production or GPU latency measurement.', '',
'## 2. Model comparison — RetailRocket sample pilot', '',
'| Model | HR@10 mean ± SD | NDCG@10 mean ± SD | Fit seconds mean ± SD | Latency ms mean ± SD |',
'|---|---:|---:|---:|---:|']
for r in rows:
 md.append(f"| {label_map.get(r['model'],r['model'])} | {fmt(r['hr@10_mean'],3)} ± {fmt(r['hr@10_std'],3)} | {fmt(r['ndcg@10_mean'],4)} ± {fmt(r['ndcg@10_std'],4)} | {fmt(r['training_seconds_mean'],3)} ± {fmt(r['training_seconds_std'],3)} | {fmt(r['latency_ms_mean'],3)} ± {fmt(r['latency_ms_std'],3)} |")
md += ['', '**Interpretation.** On this pilot sample, Item-kNN has the highest measured HR@10 and NDCG@10. All three one-epoch neural models scored zero on the fixed 200-query slice. This is not evidence that neural recommenders generally fail; it indicates that this small one-epoch CPU pilot did not learn useful rankings under the selected setup. The pilot’s HR/NDCG standard deviations are zero because the fixed test queries and baseline ranking outcomes are unchanged across seeds; neural predictions also remained zero-hit.', '',
'## 3. Session length and click-order sensitivity', '',
'Q2 uses a deterministic random sample of up to 100 eligible test queries per original session-length bucket. Bucket query counts in the sample test partition were 100, 100, 100, 72 and 72 for lengths 1, 2–5, 6–10, 11–20 and >20 respectively.', '',
'| Model | 1 | 2–5 | 6–10 | 11–20 | >20 |',
'|---|---:|---:|---:|---:|---:|']
q2={}
for r in q23['results']:
 if r['analysis']=='session_length_bucket': q2.setdefault(r['model'],{})[r['bucket']]=r['ndcg@10']
for m in ['most_popular','item_knn','session_knn','gru','lstm','transformer']:
 vals=q2.get(m,{})
 md.append('| '+label_map.get(m,m)+' | '+' | '.join(fmt(vals.get(b,0),3) for b in ['1','2-5','6-10','11-20','>20'])+' |')
md += ['', 'The similarity baselines show their strongest sampled NDCG in the 11–20 bucket, while all three neural models are near zero in this one-epoch pilot. The bucket samples are small and should be treated as exploratory, not a reliable crossover estimate.', '',
'**Q3 — shuffled prefixes (200 held-out queries, seed 42):**']
md += ['| Model | HR@10 | NDCG@10 |', '|---|---:|---:|']
for r in q23['results']:
 if r['analysis']=='shuffled_prefix': md.append(f"| {label_map.get(r['model'],r['model'])} | {fmt(r['hr@10'],3)} | {fmt(r['ndcg@10'],4)} |")
md += ['', 'Shuffling had no measurable effect on popularity, item-kNN or session-kNN in this sample; the neural models remained at zero HR/NDCG before and after shuffling. The baseline behavior is consistent with their order-insensitive implementation, while the neural result is inconclusive because the pilot models did not achieve hits.', '',
'## 4. GRU nearest neighbours (Q4)', '',
'The following are cosine-nearest neighbours from the trained GRU output-vector checkpoint (seed 42; 64-dimensional checkpoint trained on the 20k-session RetailRocket sample). Product metadata is not included, so semantic labels cannot be assigned.', '',
'| Query item ID | 5 nearest item IDs (cosine similarity) |', '|---:|---|']
for r in nn['queries']:
 near=', '.join(f"{x['item_id']} ({x['cosine_similarity']:.3f})" for x in r['nearest_neighbours'])
 md.append(f"| {r['query_item_id']} | {near} |")
md += ['', 'This is an actual model-space neighbour list, but without product metadata it cannot establish whether the neighbours are semantically similar products.', '',
'## 5. Scale and cold start (Q5–Q6)', '',
'**Q5 — 1M-item exact scoring:** a synthetic random-vector benchmark with 1,000,000 vectors × 64 dimensions measured exact brute-force top-10 retrieval at mean 33.10 ms, median 26.81 ms and p95 46.91 ms over 30 single-query runs. The vector matrix occupied 244.14 MiB. This CPU result exceeds the 20 ms target. HNSW could not be installed because package-host DNS was unavailable; therefore HNSW recall, build time and speed-up remain unmeasured. This benchmark tests the exact scorer only, not learned RetailRocket embeddings.', '',
'**Q6 — brand-new item:** none of the six recommenders can recommend a genuinely unseen item in the current interaction-only design. Popularity has no count; item/session-kNN have no co-occurrence/session evidence; GRU/LSTM/Transformer have no learned output vector. A metadata/content encoder or an explicit exploration mechanism is required.', '',
'## 6. Evaluation protocol (Q7)', '',
'One-seed comparison on 200 queries per protocol (same 20k-session sample):', '',
'| Model | Strict-time NDCG@10 | Leave-last-out NDCG@10 |', '|---|---:|---:|']
strict42=json.loads((ROOT/'results/tables/retailrocket_sample_pilot_seed42.json').read_text())
strict42={r['model']:r for r in strict42}
for r in q7:
 md.append(f"| {label_map.get(r['model'],r['model'])} | {fmt(strict42[r['model']]['ndcg@10'],4)} | {fmt(r['ndcg@10'],4)} |")
md += ['', 'The protocol changes NDCG values and the relative ranking among the non-neural baselines. This is a pilot observation only: one seed and 200 queries per protocol.', '',
'## 7. Embedding visualization and remaining gaps', '',
'The archive includes a PCA projection of the trained GRU output embeddings, coloured by unsupervised K-means cluster. It is a real learned-embedding visualization, but it is **not category-coloured**. The RetailRocket item-property/category-tree files were not present, so a valid category-coloured map cannot be generated from this archive.', '',
'MovieLens 1M is also absent. The full 831,966-session prepared dataset was not used for model evaluation; the pilot used the 20,000-session sample. The full six-model comparison over all held-out queries, longer training budgets, GPU training, HNSW 1M-item recall/speed, and category metadata map remain outstanding.', '',
'## 8. Reproduction', '',
'```bash', 'python scripts/prepare_data.py --dataset retailrocket --input data/raw/events.csv --output data/processed/retailrocket_sessions.jsonl', 'python scripts/run_retailrocket_sample_pilot.py --seed 42', 'python scripts/run_retailrocket_sample_pilot.py --seed 43', 'python scripts/run_retailrocket_sample_pilot.py --seed 44', '```', '',
'The submitted archive retains the prepared 20k-session sample and the exact per-seed JSON outputs. The full raw CSV is excluded to keep the package compact; users must obtain the RetailRocket source file separately to regenerate the sample.', '',
'**Conclusion.** The project now demonstrates a working six-model CPU pilot on actual RetailRocket interactions, plus sample-level sequence, neighbour, protocol and exact-scaling analyses. It is a substantial improvement over the synthetic-only package, but it is not a completed response to every full-scale assignment requirement.']
(ROOT/'FINAL_REPORT.md').write_text('\n'.join(md),encoding='utf-8')

# ReportLab PDF, four pages
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='Small',parent=styles['BodyText'],fontSize=7.4,leading=9.1,spaceAfter=3))
styles.add(ParagraphStyle(name='Tiny',parent=styles['BodyText'],fontSize=6.4,leading=7.8))
styles.add(ParagraphStyle(name='H1x',parent=styles['Heading1'],fontSize=16,leading=19,spaceAfter=7))
styles.add(ParagraphStyle(name='H2x',parent=styles['Heading2'],fontSize=10.5,leading=13,spaceBefore=5,spaceAfter=4))
styles.add(ParagraphStyle(name='Warn',parent=styles['BodyText'],fontSize=8,leading=10,borderColor=colors.grey,borderWidth=.5,borderPadding=5,spaceAfter=7))
P=lambda t,style='Small': Paragraph(t,styles[style])
def table(data,widths=None,fontsize=6.7):
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8EDF3')),('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#172B4D')),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),fontsize),('LEADING',(0,0),(-1,-1),fontsize+1.3),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#AAB4C0')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
 return t
story=[]
story += [P('Project 5 — What Will They Click Next?','H1x'),P('Session recommenders vs. item similarity | Evidence-scoped report | 15 December 2026'),P('<b>Important scope note:</b> This is a measured RetailRocket pilot, not a full-data completion. It uses a deterministic 20,000-session sample, three seeds, one CPU epoch for neural models and the same 200 held-out queries per seed. Do not describe it as full RetailRocket or GPU-scale evaluation.','Warn'),P('1. Data and method','H2x'),P('The local RetailRocket events file was sessionized using the project 30-minute inactivity rule. The prepared file contained 831,966 sessions; a deterministic every-41st-record sample yielded 20,000 sessions, 30,561 interactions and 19,649 distinct items overall. The 70% / 10% / 20% strict-time split produced a 14,381-item training catalog. Each model was evaluated on the same first 200 eligible held-out queries for seeds 42, 43 and 44. Neural models used one CPU epoch, 32-dimensional embeddings, batch size 128 and whole-session input.'),P('2. Six-model comparison — sample pilot','H2x')]
data=[['Model','HR@10 mean ± SD','NDCG@10 mean ± SD','Fit s mean ± SD','Latency ms mean ± SD']]
for r in rows: data.append([label_map.get(r['model'],r['model']),f"{r['hr@10_mean']:.3f} ± {r['hr@10_std']:.3f}",f"{r['ndcg@10_mean']:.4f} ± {r['ndcg@10_std']:.4f}",f"{r['training_seconds_mean']:.3f} ± {r['training_seconds_std']:.3f}",f"{r['latency_ms_mean']:.3f} ± {r['latency_ms_std']:.3f}"])
story += [table(data,[29*mm,30*mm,34*mm,31*mm,33*mm],6.5),Spacer(1,4),P('Item-kNN has the highest pilot HR@10 and NDCG@10. All three one-epoch neural models recorded zero hits on the fixed 200-query slice. This is a limitation of this short CPU pilot, not a general conclusion about neural recommenders.'),Image(str(ROOT/'results/plots/retailrocket_sample_ndcg.png'),width=160*mm,height=90*mm),PageBreak()]
story += [P('3. Session length and click order','H1x'),P('Q2: NDCG@10 by original session length. Up to 100 queries were sampled randomly per bucket with seed 42; buckets with fewer than 100 use all eligible queries.','Small')]
q2={}
for r in q23['results']:
 if r['analysis']=='session_length_bucket': q2.setdefault(r['model'],{})[r['bucket']]=r
bdata=[['Model','1 (n=100)','2–5 (n=100)','6–10 (n=100)','11–20 (n=72)','>20 (n=72)']]
for m in ['most_popular','item_knn','session_knn','gru','lstm','transformer']:
 bdata.append([label_map.get(m,m)]+[f"{q2[m][b]['ndcg@10']:.3f}" for b in ['1','2-5','6-10','11-20','>20']])
story += [table(bdata,[29*mm,27*mm,27*mm,27*mm,29*mm,25*mm],6.5),Spacer(1,4),P('The similarity baselines show their strongest sampled NDCG in the 11–20 bucket; neural scores remain near zero. These small buckets are exploratory and do not establish a robust crossover point.'),P('Q3: shuffled-prefix results on the same 200 held-out queries (seed 42).','H2x')]
shuf=[r for r in q23['results'] if r['analysis']=='shuffled_prefix']
sdata=[['Model','HR@10','NDCG@10']]+[[label_map.get(r['model'],r['model']),f"{r['hr@10']:.3f}",f"{r['ndcg@10']:.4f}"] for r in shuf]
story += [table(sdata,[55*mm,35*mm,40*mm],6.8),Spacer(1,4),P('Shuffling leaves the three baselines unchanged in this pilot, consistent with their order-insensitive scoring. Neural models remain at zero hits before and after shuffling, so no strong order-sensitivity conclusion can be drawn.'),Image(str(ROOT/'results/plots/retailrocket_sample_latency.png'),width=150*mm,height=84*mm),PageBreak()]
story += [P('4. GRU neighbours, scale and cold start','H1x'),P('Q4: Five nearest neighbours by cosine similarity in the trained GRU output-embedding space (seed 42). Item metadata is absent, so semantic descriptions are not available.','Small')]
nd=[['Query item','Five nearest item IDs (cosine similarity)']]
for r in nn['queries']:
 nd.append([str(r['query_item_id']),'; '.join(f"{x['item_id']} ({x['cosine_similarity']:.2f})" for x in r['nearest_neighbours'])])
story += [table(nd,[27*mm,150*mm],6.5),Spacer(1,4),P('Q5: 1M-item exact-scoring stress test. Synthetic random vectors, 64 dimensions, top-10, 30 single-query measurements.','H2x'),table([['Catalog','Exact mean','Median','P95','Vector memory'],['1,000,000','33.10 ms','26.81 ms','46.91 ms','244.14 MiB']],[38*mm,32*mm,32*mm,32*mm,43*mm],6.8),P('Exact brute-force scoring exceeded the 20 ms target on this CPU. HNSW could not be installed because package-host DNS failed; HNSW recall, build time and speed-up are not measured. This synthetic benchmark is not a learned-product-vector benchmark.'),P('Q6: None of the six interaction-only recommenders can recommend a truly unseen item: it has no popularity count, neighbour evidence or learned output vector. A content/metadata encoder or exploration mechanism is required.'),P('5. Protocol comparison (Q7)','H2x')]
strict42={r['model']:r for r in json.loads((ROOT/'results/tables/retailrocket_sample_pilot_seed42.json').read_text())}
q7data=[['Model','Strict-time NDCG','Leave-last-out NDCG']]
for r in q7: q7data.append([label_map.get(r['model'],r['model']),f"{strict42[r['model']]['ndcg@10']:.4f}",f"{r['ndcg@10']:.4f}"])
story += [table(q7data,[60*mm,50*mm,55*mm],6.7),P('One seed and 200 queries per protocol. The protocol changes the observed scores and baseline ranking, but this is only a pilot signal.'),PageBreak()]
story += [P('6. Discussion, visualisation and remaining work','H1x'),P('The archive includes a PCA projection of the trained GRU output embeddings, coloured by unsupervised K-means cluster. It is a genuine learned-embedding visualization, but it is <b>not category-coloured</b>. RetailRocket item-property and category-tree files were not present, so a valid category-coloured map cannot be produced from the available files.'),Image(str(ROOT/'results/plots/gru_output_embeddings_pca_kmeans.png'),width=150*mm,height=105*mm),P('What this pilot establishes','H2x'),P('A complete six-model CPU training/evaluation path works on a deterministic sample of actual RetailRocket interactions. The baseline methods outperform the one-epoch neural pilot on this tiny fixed query slice. Similarity methods have higher measured latency than popularity, while the Transformer/LSTM are slower than GRU in this CPU run. Exact 1M-item scoring is above 20 ms on this host.'),P('What remains incomplete','H2x'),P('The 20k-session sample is not the full prepared dataset. Neural training is only one epoch on CPU, not the requested GPU budget. The fixed 200-query evaluation is a small pilot. HNSW is unavailable, so its recall/latency trade-off is unknown. MovieLens 1M and category metadata are absent. The requested category-coloured embedding map is therefore not delivered; the K-means-coloured PCA plot is clearly labelled as a substitute. Full-data three-seed metrics, longer training, HNSW 1M comparison and category metadata analysis remain necessary for full compliance. The automated suite ran 35 tests: 33 passed and 2 HNSW-related tests were skipped because hnswlib was unavailable.'),P('Reproduction commands','H2x'),P('<font name="Courier">python scripts/run_retailrocket_sample_pilot.py --seed 42<br/>python scripts/run_retailrocket_sample_pilot.py --seed 43<br/>python scripts/run_retailrocket_sample_pilot.py --seed 44</font>'),P('The archive includes the 20k-session prepared sample, per-seed JSON metrics, summary CSV/JSON, Q2/Q3 and Q7 outputs, GRU neighbour list, exact 1M benchmark and PCA visualization. The 90 MB raw CSV, nested ZIP, assignment PDF and planning artifacts are excluded for a compact submission.'),P('<b>Conclusion:</b> This is a materially improved, reproducible RetailRocket sample pilot, not a fully completed empirical comparison at the assignment’s full-data and 1M-item scale.')]

def footer(canvas,doc):
 canvas.saveState(); canvas.setFont('Helvetica',7); canvas.setFillColor(colors.grey); canvas.drawString(18*mm,10*mm,'Project 5 | RetailRocket sample pilot — limitations explicitly stated'); canvas.drawRightString(192*mm,10*mm,f'Page {doc.page}'); canvas.restoreState()
doc=SimpleDocTemplate(str(ROOT/'FINAL_REPORT.pdf'),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=14*mm,bottomMargin=16*mm)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print('Wrote report markdown and 4-page PDF')
