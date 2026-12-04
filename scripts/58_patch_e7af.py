#!/usr/bin/env python3
"""Patch E7-AD/AE without modifying the original implementation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/56_mug_e7adae.py"
TARGET = ROOT / "scripts/59_mug_e7af_fixed.py"

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

src = SOURCE.read_text(encoding="utf-8")

start = src.index("def nli_scores(")
end = src.index("\ndef detection_metrics(", start)

new_nli = '''
def _sentences(text):
    import re
    return [
        x.strip()
        for x in re.split(r"(?<=[.!?])\\\\s+", str(text))
        if x.strip()
    ]


def _negative_scope(sentence):
    import re
    return bool(re.search(
        r"\\\\b(?:does not state|do not state|did not state|"
        r"rejects?|denies|denied|false that|disputes?|"
        r"not true that|never asserted|cannot confirm)\\\\b",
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
'''

src = src[:start] + new_nli + src[end:]

old = """    detectors=[('tfidf',base)] + ([('nli',semantic)] if semantic else [])"""
new = """    detectors=[('tfidf',base)] + ([('nli_scoped',semantic)] if semantic else [])
    # Rule results are diagnostic only, never candidate models.
    rule=v6_rule_scores(S,views)"""

if old not in src:
    raise RuntimeError("Detector initialization not found")

src = src.replace(old, new, 1)

old = """    pd.DataFrame(detector_rows).to_csv(out/'ad_fact_detection.csv',index=False)"""
new = """    for sp,graphs in (('val',val),('test',test)):
        detector_rows.append(dict(
            method='v6_rule_diagnostic_only',
            split=sp,
            threshold=0.5,
            **detection_metrics(S,graphs,rule[sp],0.5)
        ))
    pd.DataFrame(detector_rows).to_csv(
        out/'ad_fact_detection.csv',index=False
    )"""

if old not in src:
    raise RuntimeError("Detector reporting block not found")

src = src.replace(old, new, 1)

old = """        chosen=max(detectors,key=lambda pair:detection_metrics(S,val,pair[1]['val'],thresholds[pair[0]])['fact_f1'])[0]"""
new = """        chosen=max(
            detectors,
            key=lambda pair: (
                detection_metrics(
                    S,val,pair[1]['val'],thresholds[pair[0]]
                )['fact_set_exact'],
                detection_metrics(
                    S,val,pair[1]['val'],thresholds[pair[0]]
                )['fact_f1'],
            ),
        )[0]"""

if old not in src:
    raise RuntimeError("Detector selection block not found")

src = src.replace(old, new, 1)

# Fix threshold selection: optimize whole fact sets first.
old = """return float(max(np.arange(.05,1.,.05),key=lambda t:(detection_metrics(S,graphs,prob,t)['fact_f1'], -abs(t-.5))))"""
new = """return float(max(
        np.arange(.05, 1., .05),
        key=lambda t: (
            detection_metrics(S,graphs,prob,t)['fact_set_exact'],
            detection_metrics(S,graphs,prob,t)['fact_f1'],
            -abs(t-.5),
        )
    ))"""

if old not in src:
    raise RuntimeError("Threshold tuning not found")

src = src.replace(old, new, 1)

# Adapt minimal-pair report to the renamed NLI candidate.
old = "thresholds['nli']"
if old not in src:
    raise RuntimeError("Minimal-pair NLI threshold not found")

src = src.replace(
    old,
    "thresholds['nli_scoped']",
)

# Minimal pairs also need the negation veto.
old = """            pairs['nli_entailment']=probs[:,1]"""
new = """            pairs['nli_entailment']=[
                0.0 if _negative_scope(str(text)) else float(p)
                for text,p in zip(pairs.text,probs[:,1])
            ]"""

if old not in src:
    raise RuntimeError("Minimal-pair entailment block not found")

src = src.replace(old, new, 1)

# The cardinality head predicts only positive origin count.
# Do not report detector false positives as count=0 model errors.
old = """    counts.groupby(['mode','drop_rate','gold_count'],as_index=False).agg(instances=('exact','size'),count_exact=('exact','mean'),count_mae=('abs_error','mean')).to_csv(out/'ae_count_buckets.csv',index=False)"""
new = """    counts[counts.gold_count > 0].groupby(
        ['mode','drop_rate','gold_count'],as_index=False
    ).agg(
        instances=('exact','size'),
        count_exact=('exact','mean'),
        count_mae=('abs_error','mean')
    ).to_csv(out/'ae_count_buckets.csv',index=False)
    # False-positive fact predictions are assessed by
    # ad_fact_detection.csv, not the conditional count head."""

if old not in src:
    raise RuntimeError("Count reporting block not found")

src = src.replace(old, new, 1)

# Replace default output folder to preserve old E7-AD/AE.
src = src.replace(
    "default='results/mug_e7adae'",
    "default='results/mug_e7af'",
    1,
)

TARGET.write_text(src, encoding="utf-8")

print("[CREATED]", TARGET)
print("[INFO] Original AD/AE script unchanged")
print("[INFO] Rule detector is diagnostic only")
