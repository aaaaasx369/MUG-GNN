#!/usr/bin/env python3
"""AD semantic detector and AE fact count / missing-edge hybrid, V6 fixed split."""
import argparse, importlib.util, json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SFILE = ROOT/'scripts/55_mug_e7aabc_full.py'
FACTS = None

def load_previous():
    if not SFILE.exists(): raise FileNotFoundError(SFILE)
    spec=importlib.util.spec_from_file_location('mug_v6_baselines', SFILE)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def load_graphs(S, data_dir):
    views={}
    for sp in ('train','val','test'):
        p=data_dir/f'v6_{sp}.json'
        if not p.is_file(): raise FileNotFoundError(p)
        raw=json.loads(p.read_text())
        views[sp]=[S.Graph(x) for x in raw]
    ids=[g.id for v in views.values() for g in v]
    assert len(set(ids))==len(ids), 'Duplicated graph ids'
    assert all(set(g.gold).issubset(S.FACTS) for v in views.values() for g in v)
    return views

def ml_scores(S, train, val, test):
    vec, classifiers = S.detector_fit(train)
    return ({sp:S.detector_scores(graphs, vec, classifiers)
             for sp,graphs in [('train',train),('val',val),('test',test)]},(vec,classifiers))


def _sentences(text):
    import re
    return [
        x.strip()
        for x in re.split(r"(?<=[.!?])\\s+", str(text))
        if x.strip()
    ]


def _negative_scope(sentence):
    import re
    return bool(re.search(
        r"\\b(?:does not state|do not state|did not state|"
        r"rejects?|denies|denied|false that|disputes?|"
        r"not true that|never asserted|cannot confirm)\\b",
        sentence,
        flags=re.I,
    ))


def v6_rule_scores(S, views):
    """
    Diagnostic-only benchmark-specific lexical polarity rule.
    NEVER eligible for model selection or scientific E2E ranking.
    """
    result = {}

    for split, graphs in views.items():
        result[split] = {}

        for g in graphs:
            chunks = _sentences(g.target_text)
            scores = {}

            for fact, (_, claim) in S.FACTS.items():
                positive = any(
                    claim.casefold() in sentence.casefold()
                    and not _negative_scope(sentence)
                    for sentence in chunks
                )
                scores[fact] = 0.99 if positive else 0.01

            result[split][g.id] = scores

    return result


def nli_scores(S, views, model_id, batch):
    """
    Sentence-scoped NLI with explicit negation veto.

    A V6-oriented heuristic augmentation of a pretrained NLI
    model. It is NOT evidence of general negation competence.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise RuntimeError(
            "Install sentence-transformers and torch"
        ) from e

    model = CrossEncoder(model_id)
    result = {}

    for split, graphs in views.items():
        entries = []
        pairs = []

        for g in graphs:
            chunks = _sentences(g.target_text)

            for fact, (_, claim) in S.FACTS.items():
                for sentence in chunks:
                    entries.append(
                        (g.id, fact, sentence)
                    )
                    pairs.append((sentence, claim))

        raw = np.asarray(
            model.predict(
                pairs,
                batch_size=batch,
                show_progress_bar=False,
            ),
            dtype=float,
        )

        if raw.shape != (len(pairs), 3):
            raise RuntimeError(
                f"Unexpected NLI shape: {raw.shape}"
            )

        raw -= raw.max(axis=1, keepdims=True)
        probs = np.exp(raw)
        probs /= probs.sum(axis=1, keepdims=True)

        result[split] = {
            g.id: {
                fact: 0.0
                for fact in S.FACTS
            }
            for g in graphs
        }

        for i, (gid, fact, sentence) in enumerate(entries):
            entailment = float(probs[i, 1])

            # This veto is applied to an individual sentence,
            # rather than to the whole multi-fact target.
            if _negative_scope(sentence):
                entailment = 0.0

            result[split][gid][fact] = max(
                result[split][gid][fact],
                entailment,
            )

    return result, model

def detection_metrics(S,graphs,prob,t):
    y=np.array([[int(f in g.gold) for f in S.FACTS] for g in graphs],dtype=int)
    p=np.array([[prob[g.id][f] for f in S.FACTS] for g in graphs])
    pred=(p>=t).astype(int)
    return dict(fact_f1=f1_score(y,pred,average='micro',zero_division=0),
                fact_macro_f1=f1_score(y,pred,average='macro',zero_division=0),
                fact_set_exact=float(np.all(y==pred,axis=1).mean()),
                total_facts=int(y.sum()), graph_count=len(graphs))

def best_threshold(S,graphs,prob):
    return float(max(
        np.arange(.05, 1., .05),
        key=lambda t: (
            detection_metrics(S,graphs,prob,t)['fact_set_exact'],
            detection_metrics(S,graphs,prob,t)['fact_f1'],
            -abs(t-.5),
        )
    ))

def ad_minimal(S, scores_func, out):
    p=out.parent/'aa_minimal_pairs.csv'
    if not p.exists(): return None
    df=pd.read_csv(p)
    if not {'pair_id','fact','gold_positive','text'}.issubset(df): return None
    # Process using the SAME detector already selected on validation; implementation in caller.
    return df

def oof_count(S, train, seed):
    X=[];Y=[]
    folds=KFold(n_splits=3,shuffle=True,random_state=seed)
    for k,(tr,ho) in enumerate(folds.split(train),1):
        fit=[train[i] for i in tr]; held=[train[i] for i in ho]
        # Explicitly reset fold observed graphs to reproducible masked graph views
        for g in fit: g.observed=S.dropout(g,.35,seed)
        for g in held: g.observed=S.dropout(g,.35,seed)
        features=S.TextFeatures(fit)
        ranker=S.origin_train(fit,features,seed+101*k)
        vec,mods=S.detector_fit(fit)
        p=S.detector_scores(held,vec,mods)
        scores=S.origin_predict(held,features,ranker)
        for g in held:
            for f in S.FACTS:
                gold_k=len(g.gold.get(f,set()))
                if gold_k==0:continue # conditional count only, no overwhelming null class
                X.append(S.count_features(g,f,scores[g.id,f],p[g.id][f]))
                Y.append(gold_k)
        print(f'[AE OOF] seed={seed} fold={k}/3',flush=True)
    counts=Counter(Y)
    if len(counts)<2:raise RuntimeError(f'Insufficient cardinality variety: {counts}')
    sample_weights=np.array([1.0/counts[y] for y in Y],dtype=float)
    clf=ExtraTreesClassifier(n_estimators=150,min_samples_leaf=2,max_features=.9,
                             random_state=seed,n_jobs=3)
    clf.fit(np.stack(X),np.array(Y),sample_weight=sample_weights)
    return clf,counts

def count_prob(S,g,f,score,p,clf):
    x=S.count_features(g,f,score,p)
    q=np.full(4,1e-8,dtype=float)
    raw=clf.predict_proba(x[None,:])[0]
    for c,v in zip(clf.classes_,raw):
        if 1<=c<=3:q[int(c)]=float(v)
    q[0]=0
    return q

def choose_count(q,bias):
    return int(np.argmax(np.log(np.maximum(q[1:4],1e-8)) + bias*np.arange(1,4))+1)

def balanced_count_tune(S, val, detector, scores, clf, fact_t):
    # Validation oracle fact IDs allowed for calibration only, never Test-time inference.
    dataset=[]
    for g in val:
        for f in g.gold:
            q=count_prob(S,g,f,scores[g.id,f],detector[g.id][f],clf)
            dataset.append((len(g.gold[f]),q))
    if not dataset:raise RuntimeError('No val positive facts')
    labels=sorted(set(y for y,_ in dataset))
    best=None
    for bias in np.linspace(-1.5,1.5,25):
        recalls=[np.mean([choose_count(q,bias)==y for y,q in dataset if y==cl]) for cl in labels]
        balanced=float(np.mean(recalls))
        exact=float(np.mean([choose_count(q,bias)==y for y,q in dataset]))
        mae=float(np.mean([abs(choose_count(q,bias)-y) for y,q in dataset]))
        key=(balanced,-mae,exact,-abs(bias))
        if best is None or key>best[0]:best=(key,float(bias))
    return best[1],dict(balanced_accuracy=best[0][0],val_labels=labels)

def infer(S,g,score,edge_records,mode,k,edge_t,alpha,epsilon):
    observed=g.ancestors(g.observed)
    hard=g.ancestors(g.observed|S.inferred_edges(edge_records,edge_t))
    paths=S.soft_paths(g,edge_records,edge_t)
    if mode=='observed':scope=observed
    elif mode=='hard':scope=hard
    elif mode=='soft':scope={n for n in g.candidates if paths[n]>0}
    elif mode in ('temporal','hybrid'):scope=set(g.candidates)
    else:raise ValueError(mode)
    def val(n):
        if mode in ('soft','hybrid'):
            prior=paths[n] if mode=='soft' else epsilon+(1-epsilon)*paths[n]
            return score[n]*max(prior,1e-8)**alpha
        return score[n]
    ranked=sorted((n for n in g.candidates if n in scope),key=lambda n:(-val(n),g.nodes[n]['time'],str(n)))
    return set(ranked[:k])

def preds(S,graphs,detector,ranks,clf,edge_model,features,config,rate,seed,mode,oracle_count=False):
    result={}; count_rows=[]
    for g in graphs:
        g.observed=S.dropout(g,rate,seed)
        edges=S.edge_scores(g,features,edge_model)
        output={}
        for f in S.FACTS:
            p=detector[g.id][f]
            if p<config['fact_t']:continue
            q=count_prob(S,g,f,ranks[g.id,f],p,clf)
            k=len(g.gold.get(f,set())) if oracle_count else choose_count(q,config['bias'])
            origins=infer(S,g,ranks[g.id,f],edges,mode,k,
                          config['edge_t'],config['alpha'],config['epsilon'])
            if origins: output[f]=origins
            count_rows.append(dict(graph_id=g.id,fact=f,seed=seed,drop_rate=rate,mode=mode,
                                   gold_count=len(g.gold.get(f,set())),pred_count=len(origins),requested=k,
                                   oracle_count=int(oracle_count)))
        result[g.id]=output
    return result,count_rows

def val_hybrid(S,val,det,ranker,clf,edge_model,features,config,seed):
    # select path prior on validation only, using a range of missing edge rates
    best=None
    val_rank_cache={}
    for rate in (.25,.5,.75):
        for g in val:g.observed=S.dropout(g,rate,seed)
        val_rank_cache[rate]=S.origin_predict(val,features,ranker)
    for alpha in (0.0,0.5,1.0,2.0):
        for epsilon in (.05,.25,.5,1.0):
            cfg={**config,'alpha':alpha,'epsilon':epsilon}
            vals=[]
            for rate in (.25,.5,.75):
                p,_=preds(S,val,det,val_rank_cache[rate],clf,edge_model,features,cfg,rate,seed,'hybrid')
                metric,_=S.evaluate(val,p)
                vals.append(metric)
            objective=(float(np.mean([v['nonempty_exact'] for v in vals])),
                       float(np.mean([v['origin_f1'] for v in vals])),
                       -alpha,-epsilon)
            if best is None or objective>best[0]:best=(objective,alpha,epsilon)
    return float(best[1]),float(best[2])

def bootstrap_graph(df,mode_a,mode_b,rate,reps=1000):
    part=df[df.drop_rate==rate]
    index=['graph_id','seed']
    a=part[part['mode']==mode_a].set_index(index)['graph_exact']
    b=part[part['mode']==mode_b].set_index(index)['graph_exact']
    delta=(a-b).unstack('seed')
    if delta.isna().any().any() or delta.empty:raise RuntimeError('Unpaired or empty graph-seed matrix')
    arr=delta.to_numpy(); rng=np.random.default_rng(20261109+int(rate*1000)); draw=[]
    for _ in range(reps):draw.append(float(arr[rng.integers(0,len(arr),len(arr))].mean()))
    lo,hi=np.percentile(draw,[2.5,97.5])
    return dict(drop_rate=rate,comparison=f'{mode_a}_minus_{mode_b}',delta=float(arr.mean()),
                ci95_low=float(lo),ci95_high=float(hi),n_graphs=len(arr),seeds=arr.shape[1])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',default='results/mug_e7aabc/data')
    ap.add_argument('--out',default='results/mug_e7af')
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    ap.add_argument('--nli',action='store_true',help='Use HF NLI model (requires download)')
    ap.add_argument('--nli-model',default='cross-encoder/nli-distilroberta-base')
    ap.add_argument('--batch',type=int,default=16)
    args=ap.parse_args()
    S=load_previous(); views=load_graphs(S,Path(args.data_dir))
    train,val,test=(views[sp] for sp in ('train','val','test'))
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    for g in train+val:g.observed=S.dropout(g,.35,11)
    base,tfidf_model=ml_scores(S,train,val,test)
    semantic=None
    if args.nli:semantic,_=nli_scores(S,views,args.nli_model,args.batch)
    detectors=[('tfidf',base)] + ([('nli_scoped',semantic)] if semantic else [])
    # Rule results are diagnostic only, never candidate models.
    rule=v6_rule_scores(S,views)
    detector_rows=[]; thresholds={}
    for name,score in detectors:
        t=best_threshold(S,val,score['val'])
        thresholds[name]=t
        for sp,graphs in (('val',val),('test',test)):
            detector_rows.append(dict(method=name,split=sp,threshold=t,**detection_metrics(S,graphs,score[sp],t)))
    for sp,graphs in (('val',val),('test',test)):
        detector_rows.append(dict(
            method='v6_rule_diagnostic_only',
            split=sp,
            threshold=0.5,
            **detection_metrics(S,graphs,rule[sp],0.5)
        ))
    pd.DataFrame(detector_rows).to_csv(
        out/'ad_fact_detection.csv',index=False
    )
    print('[AD] Detector scores:',pd.DataFrame(detector_rows).to_string(index=False),flush=True)
    if semantic:
        # Selection of architecture on VALIDATION only.
        chosen=max(
            detectors,
            key=lambda pair: (
                detection_metrics(
                    S,val,pair[1]['val'],thresholds[pair[0]]
                )['fact_set_exact'],
                detection_metrics(
                    S,val,pair[1]['val'],thresholds[pair[0]]
                )['fact_f1'],
            ),
        )[0]
    else:chosen='tfidf'
    scores=dict(detectors)[chosen]; chosen_t=thresholds[chosen]
    (out/'ad_detector_selection.json').write_text(json.dumps(dict(chosen=chosen,threshold=chosen_t,nli=args.nli),indent=2))
    # Minimal pairs: independent NLI inference, when requested. This does not train on test pairs.
    mp=Path(args.data_dir).parent/'aa_minimal_pairs.csv'
    if mp.exists():
        pairs=pd.read_csv(mp)
        if {'pair_id','fact','gold_positive','text'}.issubset(pairs.columns):
            vec,cls=tfidf_model
            vectors=vec.transform(pairs.text.astype(str).tolist())
            baseline=[]
            for i,r in enumerate(pairs.itertuples(index=False)):
                clf=cls[r.fact]
                baseline.append(float(clf) if isinstance(clf,float) else float(clf.predict_proba(vectors[i])[0,1]))
            pairs['tfidf_probability']=baseline
            pairs['tfidf_pred']=(pairs.tfidf_probability>=thresholds['tfidf']).astype(int)
            pairs['tfidf_correct']=(pairs.tfidf_pred==pairs.gold_positive).astype(int)
            pairs['tfidf_pair_both_correct']=pairs.groupby('pair_id')['tfidf_correct'].transform('min')
        if semantic:
            from sentence_transformers import CrossEncoder
            model=CrossEncoder(args.nli_model)
            batch=[(str(r.text),S.FACTS[r.fact][1]) for r in pairs.itertuples(index=False)]
            raw=np.asarray(model.predict(batch,batch_size=args.batch,show_progress_bar=False));raw-=raw.max(axis=1,keepdims=True)
            probs=np.exp(raw);probs/=probs.sum(axis=1,keepdims=True)
            pairs['nli_entailment']=[
                0.0 if _negative_scope(str(text)) else float(p)
                for text,p in zip(pairs.text,probs[:,1])
            ]
            pairs['nli_pred']=(pairs.nli_entailment>=thresholds['nli_scoped']).astype(int)
            pairs['nli_correct']=(pairs.nli_pred==pairs.gold_positive).astype(int)
            pairs['pair_correct_both']=pairs.groupby('pair_id')['nli_correct'].transform('min')
        pairs.to_csv(out/'ad_minimal_pair_audit.csv',index=False)
    graph_rows=[]; metrics=[]; count_rows=[]; configs=[];oracle_rows=[]
    # Explicit benchmark caveat: V6 synthetic source wording is still formulaic.
    for seed in args.seeds:
        print(f'[AE SEED] {seed}',flush=True)
        for g in train:g.observed=S.dropout(g,.35,seed)
        for g in val:g.observed=S.dropout(g,.35,seed)
        feat=S.TextFeatures(train)
        count_head,distribution=oof_count(S,train,seed)
        ranker=S.origin_train(train,feat,seed)
        valrank=S.origin_predict(val,feat,ranker)
        edge_head=S.edge_train(train,feat,seed)
        edge_t=max((.4,.55,.7,.85),key=lambda t:S.edge_measure(val,feat,edge_head,t))
        bias,bias_stats=balanced_count_tune(S,val,scores['val'],valrank,count_head,chosen_t)
        config=dict(fact_t=chosen_t,bias=bias,edge_t=edge_t,alpha=0.,epsilon=1.)
        alpha,eps=val_hybrid(S,val,scores['val'],ranker,count_head,edge_head,feat,config,seed)
        config.update(alpha=alpha,epsilon=eps)
        configs.append(dict(seed=seed,detector=chosen,**config,train_count_distribution=json.dumps(distribution),**bias_stats))
        print('[AE CONFIG]',configs[-1],flush=True)
        for rate in (0.,.25,.5,.75):
            for g in test:g.observed=S.dropout(g,rate,seed)
            ranks=S.origin_predict(test,feat,ranker)
            for mode in ('observed','hard','soft','temporal','hybrid'):
                predicted,cr=preds(S,test,scores['test'],ranks,count_head,edge_head,feat,config,rate,seed,mode)
                stat,cases=S.evaluate(test,predicted)
                # Actual fact detector metric reported separately, not conflated with provenance success.
                dstat=detection_metrics(S,test,scores['test'],chosen_t)
                metrics.append(dict(seed=seed,drop_rate=rate,mode=mode,**stat,detector_fact_f1=dstat['fact_f1']))
                for r in cases:graph_rows.append(dict(seed=seed,drop_rate=rate,mode=mode,**r))
                count_rows.extend(cr)
                if mode=='hybrid':
                    oracle_pred,_=preds(S,test,scores['test'],ranks,count_head,edge_head,feat,config,rate,seed,mode,oracle_count=True)
                    os,_=S.evaluate(test,oracle_pred)
                    oracle_rows.append(dict(seed=seed,drop_rate=rate,mode='hybrid_oracle_count',**os))
                print(f'[AE] seed={seed} drop={rate:.2f} mode={mode} exact={stat["graph_exact"]:.4f} multi={stat["multi_fact_exact"]:.4f}',flush=True)
        pd.DataFrame(metrics).to_csv(out/'ae_seed_metrics.csv',index=False)
        pd.DataFrame(graph_rows).to_csv(out/'ae_graph_cases.csv',index=False)
        pd.DataFrame(count_rows).to_csv(out/'ae_count_cases.csv',index=False)
        pd.DataFrame(configs).to_csv(out/'ae_val_configs.csv',index=False)
        pd.DataFrame(oracle_rows).to_csv(out/'ae_oracle_count.csv',index=False)
        print('[SEED COMPLETE]',seed,flush=True)
    summary=pd.DataFrame(metrics).groupby(['drop_rate','mode'],as_index=False)[['graph_exact','nonempty_exact','origin_f1','multi_fact_exact','count2_exact','count3_exact','detector_fact_f1']].mean()
    summary.to_csv(out/'ae_summary.csv',index=False)
    cases=pd.DataFrame(graph_rows)
    bs=[]
    for rate in (0.,.25,.5,.75):
        for a,b in [('hard','observed'),('soft','hard'),('hybrid','soft'),('hybrid','temporal'),('hybrid','observed')]:
            bs.append(bootstrap_graph(cases,a,b,rate))
    pd.DataFrame(bs).to_csv(out/'ae_bootstrap.csv',index=False)
    counts=pd.DataFrame(count_rows)
    counts['exact']=(counts.gold_count==counts.pred_count).astype(int)
    counts['abs_error']=abs(counts.gold_count-counts.pred_count)
    counts[counts.gold_count > 0].groupby(
        ['mode','drop_rate','gold_count'],as_index=False
    ).agg(
        instances=('exact','size'),
        count_exact=('exact','mean'),
        count_mae=('abs_error','mean')
    ).to_csv(out/'ae_count_buckets.csv',index=False)
    # False-positive fact predictions are assessed by
    # ad_fact_detection.csv, not the conditional count head.
    print('[SUMMARY]\n',summary.to_string(index=False),flush=True)
    print('[DONE] E7-AD/AE finished',flush=True)

if __name__=='__main__':main()
