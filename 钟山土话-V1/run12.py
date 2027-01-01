"""Run12. python run12.py <folder with zs_NNN.wav>. No blind clips."""
import random
import sys
from collections import Counter
from itertools import groupby, permutations
from pathlib import Path

import numpy as np
from run11 import read, units
from run11_mini import distance, features, train


def augment(x, cuts, rng):
    # Independent one-frame shift and four-band mask per clip. Never cross a cut.
    result = []
    for clip in np.split(x, cuts):
        idx = np.arange(len(clip)) + rng.integers(-1, 2)
        z = clip[idx.clip(0, len(clip)-1)].copy()
        start = rng.integers(37)
        z[:, start*9:(start+4)*9] = 0
        result.append(z)
    return np.vstack(result) + rng.normal(0, .08, x.shape)


def evaluate(keys, words, vocab, scores, detail=False, quiet=False):
    # Bag counts measure same-unit hits; edit distance separately checks order.
    ref, hyp, hit = Counter(), Counter(), Counter()
    err = count = 0
    for k in keys:
        y = words[k]
        p = [vocab[j] for j, _ in groupby(scores[k].argmax(1)) if j]
        known = Counter(t for t in y if t in vocab)
        ref.update(known)
        hyp.update(p)
        hit.update(known & Counter(p))
        err += distance(y, p)
        count += len(y)
        if detail:
            print(k, 'pred', ' '.join(p), 'hit', dict(known & Counter(p)))
    # For each repeated token, rank positive clips against negative clips.
    pairs = []
    for token in sorted(ref):
        j = vocab.index(token)
        peaks = {k: scores[k][:, j].max() for k in keys}
        pairs.extend((peaks[a] > peaks[b]) + .5*(peaks[a] == peaks[b])
                     for a, b in permutations(keys, 2)
                     if token in words[a] and token not in words[b])
    h, r, n = sum(hit.values()), sum(ref.values()), sum(hyp.values())
    if not quiet:
        print('edits', err, count, 'hits/ref/pred', h, r, n,
          'rank', sum(pairs), len(pairs))
    if detail:
        print('token hit/ref/pred', {t: (hit[t], ref[t], hyp[t])
                                    for t in sorted(ref.keys() | hyp.keys())})
    return 2*h/(r+n)


def sparse_trial(xs, words, fit, dev, test):
    # Exploratory follow-up. Select the rejection threshold with dev labels only.
    reduced = {k: x[::3] for k, x in xs.items()}
    vocab, predict = train(reduced, words, fit, steps=200, return_scores=True)
    scores = {k: predict(reduced[k]) for k in words}

    def gate(keys, cutoff):
        output = {}
        for k in keys:
            z = scores[k].copy()
            z[z.max(axis=1) < np.log(cutoff), 0] = 0.
            output[k] = z
        return output

    grid = [.001, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9]
    threshold = max(grid, key=lambda p: evaluate(
        dev, words, vocab, gate(dev, p), quiet=True))
    print('stride 3, confidence', threshold)
    for keys in (fit, dev, test):
        selected = gate(keys, threshold)
        evaluate(keys, words, vocab, selected, detail=keys is test)
    # Pair each test recording with an incorrect test transcript.
    wrong = [evaluate(test, words, vocab, dict(zip(test, perm)), quiet=True)
             for order in permutations(test) if all(i != j for i, j in zip(test, order))
             for perm in [[selected[j] for j in order]]]
    print('mismatched F1 mean', np.mean(wrong), 'n', len(wrong))


def main(folder):
    words = {int(r['编号'][-3:]): units(r['原词']) for r in read('Run11-逐句.csv')}
    keys = sorted(set(words)-{239, 240})
    random.Random(42).shuffle(keys)
    test, dev, fit = keys[:5], keys[5:10], keys[10:]+[239, 240]
    assert test == [10, 4, 11, 37, 234] and len(fit) == 36
    xs = {k: features(folder / f'zs_{k:03}.wav') for k in words}
    sparse_trial(xs, words, fit, dev, test)
    if "--sparse-only" in sys.argv:
        return
    models = []
    for method in (None, augment):
        vocab, predict = train(xs, words, fit, augment=method, return_scores=True)
        scores = {k: predict(xs[k]) for k in words}
        print('augmented' if method else 'baseline')
        evaluate(fit, words, vocab, scores)
        f1 = evaluate(dev, words, vocab, scores)
        models.append((f1, vocab, scores))
    winner = max(range(len(models)), key=lambda i: models[i][0])
    print('selected by dev F1', winner)
    for i, (_, vocab, scores) in enumerate(models):
        print('test', i)
        evaluate(test, words, vocab, scores, detail=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
