"""Predict six propagation rates from source-post embeddings with grouped validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from compare_twitter15_graph_fits import batch, errors, reverse_edges
from fit_twitter15_equivalent import ENDS, event_rates, load_events
from fit_twitter15_text_embeddings import group_ids


SCALES = np.tile([1., .01], 3)
NETWORK_MULTIPLIERS = np.array([2., 2.])
ALPHAS = (.01, .1, 1., 10., 100.)
GAMMAS = (.25, 1., 4.)
METHODS = ('training_mean', 'linear_ridge', 'rbf_ridge')
RATE_NAMES = tuple(f'{channel}_{a}_{b}' for a, b in zip((0, *ENDS), ENDS)
                   for channel in ('source', 'relay'))


def transform(rates):
    return np.log1p(rates / SCALES)


def inverse(values):
    return np.expm1(np.maximum(values, 0)) * SCALES


def get_data(args):
    events, _, _ = load_events(args.archive, args.texts)
    metadata = {}
    with args.groups.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.reader(file, delimiter='\t'):
            metadata[row[2]] = row[1]
    stories = {
        row['event']: row.get('story_group') or row['event']
        for row in json.loads(args.stories.read_text(encoding='utf-8'))
    }
    with np.load(args.embeddings) as stored:
        lookup = dict(zip(stored['ids'].tolist(), stored['embeddings']))
    eligible = [row for row in events if row['curve'][90] < 500]
    rows = [row for row in eligible if row['event'] in lookup]
    groups = group_ids([dict(original_group=metadata[row['event']], story_group=stories[row['event']])
                        for row in rows])
    ids = [row['event'] for row in rows]
    embedding = np.asarray([lookup[key] for key in ids], dtype=np.float64)
    rates = np.stack([event_rates(row).reshape(-1) for row in rows])
    curves = np.stack([row['curve'] for row in rows])
    return ids, groups, embedding, rates, curves, len(eligible)


def gram_matrices(embedding):
    linear = embedding @ embedding.T
    norms = np.diag(linear)
    distance = np.maximum(norms[:, None] + norms[None, :] - 2. * linear, 0.)
    return {None: linear, **{gamma: np.exp(-gamma * distance) for gamma in GAMMAS}}


def fit(kernel, y, indices, alpha):
    target = y[indices]
    mean = target.mean(axis=0)
    matrix = kernel[np.ix_(indices, indices)].copy()
    matrix.flat[::len(indices) + 1] += alpha
    dual = solve(matrix, target - mean, assume_a='pos', check_finite=False)
    return mean, dual


def predict(kernel, train, test, mean, dual):
    return np.maximum(kernel[np.ix_(test, train)] @ dual + mean, 0.)


def tune(kernels, y, groups, outer_train, gammas):
    best = (np.inf, None, None)
    splits = list(GroupKFold(3).split(outer_train, groups=groups[outer_train]))
    for gamma in gammas:
        kernel = kernels[gamma]
        for alpha in ALPHAS:
            total = 0.
            for fit_idx, val_idx in splits:
                train, val = outer_train[fit_idx], outer_train[val_idx]
                mean, dual = fit(kernel, y, train, alpha)
                error = predict(kernel, train, val, mean, dual) - y[val]
                total += np.square(error).sum()
            if total < best[0]:
                best = (total, gamma, alpha)
    return best[1:]


def rate_summary(true_y, estimated_y):
    residual = true_y - estimated_y
    return {
        'transformed_rmse': float(np.sqrt(np.mean(residual ** 2))),
        'original_mae_by_rate': dict(zip(RATE_NAMES,
            np.abs(inverse(true_y) - inverse(estimated_y)).mean(axis=0).tolist())),
        'transformed_rmse_by_rate': dict(zip(RATE_NAMES,
            np.sqrt(np.square(residual).mean(axis=0)).tolist())),
    }


def cross_validate(kernels, target, groups):
    predicted = {method: np.empty_like(target) for method in METHODS}
    folds = np.empty(len(groups), dtype=np.int64)
    fold_settings = []
    for fold, (train, test) in enumerate(GroupKFold(5).split(target, groups=groups), 1):
        assert not set(groups[train]) & set(groups[test])
        folds[test] = fold
        predicted['training_mean'][test] = target[train].mean(axis=0)
        settings = {'fold': fold, 'train_posts': len(train), 'test_posts': len(test),
                    'test_groups': len(np.unique(groups[test]))}
        for method, gammas in (('linear_ridge', (None,)), ('rbf_ridge', GAMMAS)):
            gamma, alpha = tune(kernels, target, groups, train, gammas)
            mean, dual = fit(kernels[gamma], target, train, alpha)
            predicted[method][test] = predict(kernels[gamma], train, test, mean, dual)
            settings[method] = {'alpha': alpha, 'gamma': gamma}
        fold_settings.append(settings)
        print(f'Fold {fold}: {len(train)} train / {len(test)} test', flush=True)
    return predicted, folds, fold_settings


def curve_summary(graph_path, predicted, truth, actual, draws):
    graphs = json.loads(graph_path.read_text(encoding='utf-8'))
    incoming, follower_counts = reverse_edges(graphs['random'], 600)
    seeds = np.random.default_rng(312190).integers(2**31 - 1, size=(len(actual), draws))
    scores, curves = {}, {}
    for name, values in {**predicted, 'observed_rate_reference': truth}.items():
        decoded = inverse(values).reshape(-1, 3, 2)
        estimates, _ = batch(incoming, follower_counts, decoded, NETWORK_MULTIPLIERS, seeds)
        loss = errors(actual, estimates).mean(axis=0)
        scores[name] = dict(zip(('objective', 'mae_1_90', 'mae_3', 'mae_21', 'mae_90'), loss.tolist()))
        curves[name] = estimates
    return scores, curves


def run(args):
    ids, groups, embedding, rates, curves, eligible = get_data(args)
    target = transform(rates)
    kernels = gram_matrices(embedding)
    with threadpool_limits(limits=2, user_api='blas'):
        predicted, folds, settings = cross_validate(kernels, target, groups)
        # Refit both models on all available posts for subsequent source-text inputs.
        all_rows = np.arange(len(groups))
        deployed = {}
        for method, gammas in (('linear_ridge', (None,)), ('rbf_ridge', GAMMAS)):
            gamma, alpha = tune(kernels, target, groups, all_rows, gammas)
            mean, dual = fit(kernels[gamma], target, all_rows, alpha)
            deployed[method] = (gamma, alpha, mean, dual)
    score = {name: rate_summary(target, estimate) for name, estimate in predicted.items()}
    count_score, simulated = curve_summary(args.graphs, predicted, target, curves, args.draws)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        input='Twitter15 source post/headline', eligible_under_500=eligible, posts=len(ids),
        unmatched_embeddings=eligible - len(ids), news_groups=len(np.unique(groups)),
        embedding_model='sentence-transformers/all-MiniLM-L6-v2',
        embedding_dimension=embedding.shape[1], outcome_scales=SCALES.tolist(),
        rate_names=RATE_NAMES, folds=settings, rate_scores=score, curve_scores=count_score,
        curve_topology='fixed random graph', curve_multipliers=NETWORK_MULTIPLIERS.tolist(),
        curve_draws=args.draws,
        trained_models={name: {'alpha': fitted[1], 'gamma': fitted[0]}
                        for name, fitted in deployed.items()})
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'held-out-rates.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['event', 'story_group', 'fold',
                         *(f'{name}_{rate}' for name in ('actual', *METHODS) for rate in RATE_NAMES)])
        restored = {name: inverse(value) for name, value in predicted.items()}
        for i, event in enumerate(ids):
            writer.writerow([event, groups[i], folds[i], *rates[i],
                             *(v for name in METHODS for v in restored[name][i])])
    np.savez_compressed(args.output / 'held-out-curves.npz', ids=ids, actual=curves, **simulated)
    for method, (gamma, alpha, mean, dual) in deployed.items():
        np.savez_compressed(args.output / f'{method}.npz', scales=SCALES, mean=mean,
                            alpha=alpha, gamma=gamma or 0.,
                            weights=embedding.T @ dual if gamma is None else dual,
                            **({'reference_embeddings': embedding} if gamma is not None else {}))
    print(json.dumps(dict(rate_scores={name: result['transformed_rmse'] for name, result in score.items()},
                          curve_scores=count_score), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'texts', 'groups', 'stories', 'embeddings', 'graphs', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=24)
    run(parser.parse_args())
