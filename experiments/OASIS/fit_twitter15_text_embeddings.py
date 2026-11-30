"""Fit Twitter15 propagation timing from source text with grouped validation."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
SEED = 42
MODES = ('4A', '4B', '4C', '4D')
ALPHAS = (1., 10., 100., 1000., 10000., 100000.)
CS = (.0001, .001, .01, .1, 1., 10.)
LANDMARKS = (3, 10, 20)
INTERPRETABLE = {
    'urgency': ('突发与紧迫性',
        ['Breaking news, confirmed moments ago.', 'Urgent warning issued as the situation unfolds.',
         'Just in, an unexpected development requires immediate attention.'],
        ['A routine report describes the usual situation.', 'A regularly scheduled update for next month.',
         'A background explanation of how things normally work.']),
    'uncertainty': ('不确定与传闻语气',
        ['Unconfirmed reports suggest it might have happened.', 'People speculate that the claim could be true.',
         'The source is unclear and the account remains disputed.'],
        ['Authorities confirmed the facts publicly.', 'The facts are documented in the official report.',
         'Witnesses verified that the statement was accurate.']),
    'follow_up': ('进展、回应与澄清',
        ['Update on the story after the initial report.', 'Officials respond to earlier claims and clarify what happened.',
         'New details have emerged in an ongoing story.'],
        ['The incident was reported publicly for the first time.', 'An event has just happened with no previous coverage.',
         'The first announcement introduces a newly reported situation.']),
    'actionability': ('可行动信息',
        ['People should follow these steps and change their plans.', 'Here is what readers can do now to stay safe.',
         'The advice tells people exactly how to respond.'],
        ['The account describes an event without suggesting a response.', 'An observation about something that happened.',
         'A factual description of the situation.']),
    'emotion': ('情绪与反常',
        ['An astonishing and shocking development prompts strong reactions.',
         'The report is heartbreaking and people react with grief.', 'People are outraged and deeply upset.'],
        ['A neutral statement provides routine factual information.', 'A standard report describes the facts plainly.',
         'The announcement uses calm and matter-of-fact language.']),
    'attribution': ('来源归因',
        ['According to a statement from the named organization.', 'The report quotes the official spokesperson.',
         'The journalist cites a named source and published evidence.'],
        ['The speaker gives an opinion without naming any source.', 'It is said to be true without evidence or attribution.',
         'A personal impression is shared with no named source.']),
    'conflict': ('争议与对立',
        ['Two groups clash and blame each other for what happened.',
         'The proposal draws criticism and a sharp public dispute.', 'A heated disagreement divides the people involved.'],
        ['The groups agree and work together.', 'The update reports ordinary cooperation.',
         'The announcement concerns a matter without public disagreement.']),
    'specificity': ('具体时间地点与数量',
        ['Twelve people arrived at 8 a.m. in the downtown district.',
         'The notice gives the date, the location and exact figures.',
         'The report specifies a named location, precise times and a total count.'],
        ['Something happened somewhere recently.', 'Some people report a vague development.',
         'The post gives a broad claim with few concrete details.']),
}
SURFACE = {
    'url': ('链接占位', r'\burl\b|https?://'),
    'hashtag': ('话题标签', r'(?<!\w)#\w+'),
    'mention': ('账号提及', r'(?<!\w)@\w+'),
    'question': ('问号', r'\?'),
    'exclamation': ('感叹号', r'!'),
    'numeric': ('数字', r'\d+'),
    'urgency_word': ('显式突发用词', r'\b(?:breaking(?: news)?|just in|urgent|developing|alert)\b'),
    'uncertainty_word': ('显式不确定用词', r'\b(?:reportedly|unconfirmed|unverified|allegedly|rumou?rs?|claims?)\b'),
    'share_request': ('请求转发', r'\b(?:please (?:rt|share|retweet)|spread the word|(?:share|retweet) this|rt if)\b'),
}
FEATURE_NAMES = ['原帖长度'] + [v[0] for v in SURFACE.values()] + [v[0] for v in INTERPRETABLE.values()]
LABELS = {
    'mean': '训练集基线', 'topic': '主题', 'surface': '字面特征', 'concept': '语义特征',
    'compact': '语义＋字面', 'selected': '训练折选 3 项', 'embedding': '完整 embedding', 'hybrid': '完整 embedding＋字面',
}


def source_data(event_file, curve_file, group_file):
    events = json.loads(event_file.read_text(encoding='utf-8'))
    curves = json.loads(curve_file.read_text(encoding='utf-8'))
    curve_map = {v['event']: v for v in curves}
    with group_file.open(encoding='utf-8-sig', newline='') as f:
        metadata = {row[2]: row[1] for row in csv.reader(f, delimiter='\t')}
    ids = {r['event'] for r in events}
    if len(ids) != len(events) or ids != set(curve_map) or ids != set(metadata):
        raise ValueError('Event, curve and metadata keys must agree')
    rows = [dict(r, original_group=metadata[r['event']]) for r in events if r['mode'] in MODES]
    actual = np.array([curve_map[r['event']]['actual'] for r in rows])
    increments = actual - actual[:, :1]
    if actual.shape != (len(rows), 31) or np.any(np.diff(actual, axis=1) < 0) or np.any(increments[:, -1] <= 0):
        raise ValueError('Expected increasing 0–90 minute curves with at least one new participant')
    normalized = increments / increments[:, -1:]
    return rows, normalized[:, 1:-1]


def group_ids(rows):
    # Connected components keep both original event keys and prior near-duplicate groups intact.
    parents = list(range(len(rows)))
    seen = {}
    for i, row in enumerate(rows):
        keys = [('original', row['original_group']), ('headline', row['story_group'])]
        for key in keys:
            j = seen.setdefault(key, i)
            while parents[j] != j:
                j = parents[j]
            k = i
            while parents[k] != k:
                k = parents[k]
            parents[max(j, k)] = min(j, k)

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    return np.array([root(i) for i in range(len(rows))])


def cleaned_headline(text):
    clean = re.sub(r'https?://\S+|\burl\b|@\w+', ' ', text, flags=re.I)
    clean = ' '.join(clean.replace('#', '').split())
    return clean or text


def encode(rows, output, model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    sentences = [cleaned_headline(r['headline']) for r in rows]
    phrases = [phrase for name, positive, negative in INTERPRETABLE.values()
               for phrase in (*positive, *negative)]
    device = 'cpu'
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    location = str(model_path) if model_path else MODEL
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
    model = AutoModel.from_pretrained(location, local_files_only=True, use_safetensors=True)
    model = model.to(device).eval()
    vectors = []
    data = sentences + phrases
    with torch.inference_mode():
        for begin in range(0, len(data), 64):
            inp = tokenizer(data[begin:begin + 64], padding=True, truncation=True,
                            max_length=256, return_tensors='pt')
            hidden = model(**inp).last_hidden_state
            mask = inp['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
    vectors = np.concatenate(vectors)
    embeds, anchors = vectors[:len(sentences)], vectors[len(sentences):]
    compact = []
    start = 0
    for _, positive, negative in INTERPRETABLE.values():
        middle = start + len(positive)
        end = middle + len(negative)
        compact.append(embeds @ (anchors[start:middle].mean(0) - anchors[middle:end].mean(0)))
        start = end
    concepts = np.column_stack(compact)
    revision = getattr(model.config, '_commit_hash', None) or (model_path.name if model_path else None)
    np.savez_compressed(output / 'embeddings.npz', ids=np.array([r['event'] for r in rows]),
                        embeddings=embeds, concepts=concepts)
    return embeds, concepts, revision


def feature_blocks(rows, embeds, concepts):
    topics = sorted({r['topic'] for r in rows})
    one_hot = np.array([[r['topic'] == name for name in topics] for r in rows], dtype=float)
    surface = np.array([[np.log1p(len(r['headline'])),
                         *[bool(re.search(p, r['headline'], re.I)) for _, p in SURFACE.values()]]
                        for r in rows], dtype=float)
    compact = np.column_stack((surface, concepts))
    return dict(topic=one_hot, surface=surface, concept=concepts, compact=compact,
                selected=compact, embedding=embeds, hybrid=np.column_stack((surface, embeds)))


def monotonic(values):
    # The cumulative fraction starts at zero, ends at one, and cannot decrease.
    return np.maximum.accumulate(np.clip(values, 0., 1.), axis=1)


def curve_score(estimator, X, y):
    return -np.abs(monotonic(estimator.predict(X)) - y).mean()


def timing_feature_score(X, y):
    return f_regression(X, y[:, 9])


def class_feature_score(X, y):
    varying = X.var(axis=0) > 0
    tests = np.zeros(X.shape[1])
    tests[varying] = f_classif(X[:, varying], y)[0]
    return tests


def grouped_cv(features, y, mode, groups):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_names = ['mean', *features]
    curve = {name: np.empty_like(y) for name in all_names}
    class_prob = {name: np.empty((len(y), len(MODES))) for name in all_names}
    fold = np.zeros(len(y), dtype=int)
    settings = []
    for f, (train, test) in enumerate(cv.split(y, mode, groups), 1):
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError('Group overlaps outer training and test folds')
        inner = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + f)
                     .split(y[train], mode[train], groups[train]))
        fold[test] = f
        curve['mean'][test] = y[train].mean(0)
        class_prob['mean'][test] = np.bincount(mode[train], minlength=4) / len(train)
        record = dict(fold=f, test_posts=len(test), test_groups=len(set(groups[test])),
                      settings={})
        for name, X in features.items():
            reg_steps, class_steps = [], []
            if name == 'selected':
                reg_steps.append(SelectKBest(timing_feature_score, k=3))
                class_steps.append(SelectKBest(class_feature_score, k=3))
            reg = GridSearchCV(make_pipeline(*reg_steps, StandardScaler(), Ridge()),
                               {'ridge__alpha': ALPHAS}, cv=inner,
                               scoring=curve_score, error_score='raise')
            classifier = GridSearchCV(
                make_pipeline(*class_steps, StandardScaler(), LogisticRegression(max_iter=600)),
                {'logisticregression__C': CS}, cv=inner, scoring='neg_log_loss', error_score='raise',
            )
            reg.fit(X[train], y[train])
            classifier.fit(X[train], mode[train])
            curve[name][test] = monotonic(reg.predict(X[test]))
            class_prob[name][test] = classifier.predict_proba(X[test])
            record['settings'][name] = dict(alpha=reg.best_params_['ridge__alpha'],
                                            c=classifier.best_params_['logisticregression__C'])
            if name == 'selected':
                for target, fit in (('timing', reg), ('classification', classifier)):
                    selector = fit.best_estimator_.named_steps['selectkbest']
                    record['settings'][name][target] = [FEATURE_NAMES[i]
                                                       for i in selector.get_support(indices=True)]
        settings.append(record)
        print(f'Fold {f}/5 complete ({len(test)} posts)', flush=True)
    if np.any(fold == 0):
        raise ValueError('Every post must receive an out-of-fold prediction')
    return curve, class_prob, fold, settings


def paired_summary(errors, reference, groups):
    delta = errors - reference
    _, index = np.unique(groups, return_inverse=True)
    grouped_diff = np.bincount(index, weights=delta)
    grouped_n = np.bincount(index)
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(grouped_n), (3000, len(grouped_n)))
    estimates = grouped_diff[sample].sum(1) / grouped_n[sample].sum(1)
    return dict(mean=float(delta.mean()), ci95=np.quantile(estimates, [.025, .975]).tolist())


def scores(y, mode, curves, prob, groups):
    errors = {k: np.abs(v - y).mean(1)*100 for k, v in curves.items()}
    ce = {k: -np.log(np.clip(v[np.arange(len(mode)), mode], 1e-15, 1.)) for k, v in prob.items()}
    return {
        k: dict(curve_mae_pp=float(errors[k].mean()),
                landmark_mae_pp={str(3*t): float(np.abs(curves[k][:, t-1] - y[:, t-1]).mean()*100)
                                 for t in LANDMARKS},
                macro_f1=float(f1_score(mode, prob[k].argmax(1), average='macro', labels=range(4))),
                accuracy=float(accuracy_score(mode, prob[k].argmax(1))),
                log_loss=float(log_loss(mode, prob[k], labels=range(4))),
                curve_delta_vs_mean=paired_summary(errors[k], errors['mean'], groups),
                class_logloss_delta_vs_mean=paired_summary(ce[k], ce['mean'], groups))
        for k in curves
    }


def coefficients(compact, y, groups, settings):
    # Report the adjusted association with cumulative participation by minute 30.
    X = StandardScaler().fit_transform(compact)
    selected = [s['settings']['compact']['alpha'] for s in settings]
    alpha = float(np.median(selected))
    target = y[:, 9] * 100
    coef = Ridge(alpha=alpha).fit(X, target).coef_
    by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(500):
        indices = np.concatenate([by_group[j] for j in rng.integers(len(by_group), size=len(by_group))])
        samples.append(Ridge(alpha=alpha).fit(X[indices], target[indices]).coef_)
    bounds = np.quantile(samples, [.025, .975], axis=0).T
    return dict(alpha=alpha, features=[
        dict(feature=FEATURE_NAMES[i], effect_pp_per_sd=float(coef[i]), ci95=bounds[i].tolist())
        for i in np.argsort(-np.abs(coef))
    ])


def export_predictions(output, rows, y, mode, groups, fold, curves, prob, compact):
    fields = ['event', 'original_group', 'validation_group', 'fold', 'topic', 'actual_mode', 'headline']
    for name in curves:
        fields.extend([f'{name}_mode', *[f'{name}_at_{3*t}' for t in LANDMARKS]])
    fields.extend(f'actual_at_{3*t}' for t in LANDMARKS)
    fields.extend(FEATURE_NAMES)
    with (output/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as h:
        writer = csv.writer(h)
        writer.writerow(fields)
        for i,r in enumerate(rows):
            data = [r['event'], r['original_group'], groups[i], fold[i], r['topic'],
                    MODES[mode[i]], r['headline']]
            for name in curves:
                data.extend([MODES[prob[name][i].argmax()], *[curves[name][i,t-1] for t in LANDMARKS]])
            data.extend([y[i,t-1] for t in LANDMARKS])
            writer.writerow([*data, *compact[i]])
    np.savez_compressed(output/'out-of-fold-curves.npz', ids=np.array([r['event'] for r in rows]),
                        actual=y, **curves)


def plot(output, report, font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    if font:
        fontManager.addfont(font)
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), layout='constrained')
    fig.suptitle('Twitter15 原帖文本与 90 分钟传播节奏', x=.02, ha='left', fontsize=17)
    ax, f1, effect = axes
    result = report['scores']
    names = [LABELS[name] for name in result]
    location = np.arange(len(names))
    colors = ['#a6afb9' if k == 'mean' else '#287c91' for k in result]
    for i, row in enumerate(result.values()):
        difference = row['curve_delta_vs_mean']
        lo, hi = difference['ci95']
        ax.plot([lo, hi], [i, i], color=colors[i], lw=1.8)
        ax.scatter(difference['mean'], i, color=colors[i], s=24, zorder=3)
    ax.set(yticks=location, yticklabels=names, xlabel='相对基线的 MAE 变化（百分点）')
    ax.invert_yaxis()
    ax.axvline(0, color='#576577', lw=1, ls='--')
    ax.set_title('留出新闻组的曲线预测', loc='left')
    f1.barh(location, [r['macro_f1'] for r in result.values()], color=colors)
    f1.set(yticks=location, yticklabels=names, xlabel='宏平均 F1')
    f1.invert_yaxis()
    f1.axvline(result['mean']['macro_f1'], color='#576577', lw=1, ls='--')
    f1.set_title('四类传播的分类表现', loc='left')
    top = report['timing_coefficients']['features'][:8]
    for i, row in enumerate(top):
        lo, hi = row['ci95']
        effect.plot([lo,hi], [i,i], color='#748799', lw=1.6)
        effect.scatter(row['effect_pp_per_sd'], i, color='#a45b2f', s=23, zorder=3)
    effect.axvline(0, color='#576577', lw=1, ls='--')
    effect.set(yticks=np.arange(len(top)), yticklabels=[r['feature'] for r in top],
               xlabel='每 1 个标准差对应的变化（百分点）')
    effect.invert_yaxis()
    effect.set_title('前 30 分钟累计占比的拟合系数', loc='left')
    for axis in axes:
        axis.grid(axis='x', alpha=.18)
        axis.set_axisbelow(True)
    fig.savefig(output/'text-propagation-validation.png', dpi=170, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('curves', type=Path)
    parser.add_argument('groups', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    inputs = (args.events, args.curves, args.groups)
    rows, y = source_data(*inputs)
    groups = group_ids(rows)
    mode = np.array([MODES.index(r['mode']) for r in rows])
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'{len(rows)} classified posts in {len(set(groups))} validation groups', flush=True)
    embeds, concepts, revision = encode(rows, args.output, args.model_path)
    features = feature_blocks(rows, embeds, concepts)
    print(f'Computed {embeds.shape[1]}-dimensional embeddings and {concepts.shape[1]} semantic features',
          flush=True)
    with threadpool_limits(limits=1):
        curves, probabilities, fold, settings = grouped_cv(features, y, mode, groups)
        evaluated = scores(y, mode, curves, probabilities, groups)
        effects = coefficients(features['compact'], y, groups, settings)
    group_sizes = Counter(groups)
    selected_counts = {
        target: Counter(name for fold_settings in settings
                        for name in fold_settings['settings']['selected'][target])
        for target in ('timing', 'classification')
    }
    report = dict(model=MODEL, revision=revision, embedding_dimension=embeds.shape[1],
                  source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in inputs},
                  posts=len(rows), original_groups=len({r['original_group'] for r in rows}),
                  validation_groups=len(group_sizes), largest_group=max(group_sizes.values()),
                  fold_settings=settings, scores=evaluated, timing_coefficients=effects,
                  selected_feature_counts=selected_counts,
                  semantic_anchors=INTERPRETABLE, surface_patterns=SURFACE)
    (args.output/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                           encoding='utf-8')
    export_predictions(args.output, rows, y, mode, groups, fold, curves, probabilities, features['compact'])
    plot(args.output, report, args.font)
    for name, r in evaluated.items():
        print(name, round(r['curve_mae_pp'],3), round(r['macro_f1'],3), round(r['log_loss'],4), flush=True)


if __name__ == '__main__':
    main()