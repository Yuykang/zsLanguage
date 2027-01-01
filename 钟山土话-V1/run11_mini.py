"""Four-clip sanity check. Pass the folder containing zs_NNN.wav as argv[1]."""
import csv
import re
import sys
import wave
from itertools import groupby
from pathlib import Path

import numpy as np

IDS = ('001', '003', '007', '033')


def features(path):
    with wave.open(str(path)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        x = np.frombuffer(f.readframes(f.getnframes()), '<i2') / 32768.
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::320]
    power = abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
    edges = 700 * (np.geomspace(1, 1 + 8000 / 700, 42) - 1)
    a, b, c = edges[:-2], edges[1:-1], edges[2:]
    hz = np.fft.rfftfreq(512, 1 / 16000)[:, None]
    filters = np.maximum(0, np.minimum((hz-a)/(b-a), (c-hz)/(c-b)))
    z = np.log(power @ filters + 1e-9)
    z = (z-z.mean(0)) / (z.std(0)+1e-5)
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(z, ((4, 4), (0, 0)), mode='edge'), 9, axis=0).reshape(len(z), -1)


def ctc(logits, target):
    # Blank is 0. Reverse the same forward recursion for posterior occupancies.
    lp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    states = np.zeros(2*len(target)+1, int)
    states[1::2] = target

    def forward(scores, labels):
        out = np.full((len(scores), len(labels)), -np.inf)
        out[0, :2] = scores[0, labels[:2]]
        skip = np.where(labels[2:] != labels[:-2], 0., -np.inf)
        for i in range(1, len(scores)):
            v = out[i-1]
            out[i] = v
            out[i, 1:] = np.logaddexp(v[1:], v[:-1])
            out[i, 2:] = np.logaddexp(out[i, 2:], v[:-2]+skip)
            out[i] += scores[i, labels]
        return out

    left = forward(lp, states)
    right = forward(lp[::-1], states[::-1])[::-1, ::-1]
    mass = np.logaddexp(*left[-1, -2:])
    post = np.exp(left + right - lp[:, states] - mass)
    grad = np.exp(lp)
    np.add.at(grad.T, states, -post.T)
    return -mass, grad


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a):
        nxt = [i+1]
        for j, y in enumerate(b):
            nxt.append(min(row[j+1]+1, nxt[-1]+1, row[j]+(x != y)))
        row = nxt
    return row[-1]


def train(xs, ys, ids, steps=100, *, augment=None, return_scores=False):
    vocab = [''] + sorted({u for i in ids for u in ys[i]})
    targets = [[vocab.index(u) for u in ys[i]] for i in ids]
    x = np.vstack([xs[i] for i in ids])
    cuts = np.cumsum([len(xs[i]) for i in ids[:-1]])
    rng = np.random.default_rng(42)
    w = rng.normal(size=(x.shape[1], 96))/np.sqrt(x.shape[1])
    v = rng.normal(size=(96, len(vocab)))*.05
    m, s = [0., 0.], [0., 0.]
    for t in range(1, steps+1):
        batch = x if augment is None else augment(x, cuts, rng)
        h = np.tanh(batch @ w)
        grad = np.vstack([ctc(z, y)[1] for z, y in
                          zip(np.split(h @ v, cuts), targets)])
        grads = [batch.T @ ((grad @ v.T)*(1-h*h)), h.T @ grad]
        for k, param in enumerate((w, v)):
            m[k] = .9*m[k]+.1*grads[k]
            s[k] = .999*s[k]+.001*grads[k]**2
            param -= .005*m[k]/(1-.9**t)/(np.sqrt(s[k]/(1-.999**t))+1e-8)

    if return_scores:
        def predict(audio):
            z = np.tanh(audio @ w) @ v
            return z - np.logaddexp.reduce(z, axis=1, keepdims=True)
        return vocab, predict

    def decode(audio):
        best = (np.tanh(audio @ w) @ v).argmax(1)
        return [vocab[k] for k, _ in groupby(best) if k]
    return decode


def main(folder):
    xs, words, phones = [], [], []
    with Path(__file__).with_name('Run11-逐句.csv').open(encoding='utf-8-sig') as f:
        rows = {r['编号']: r for r in csv.DictReader(f)}
    for key in IDS:
        row = rows['zs_'+key]
        assert not row['缺音'] and not row['待核']
        xs.append(features(folder / ('zs_'+key+'.wav')))
        words.append(re.findall('[a-z]+|[一-鿿]', row['原词']))
        seq = []
        for part in row['逐段候选'].split(' / '):
            for label in part.split('=')[1].split():
                onset, rhyme = label[:-1].split('.')
                seq.extend(['C'+onset, 'V'+rhyme, 'T'+label[-1]])
        assert len(seq) == 3*len(words[-1])
        phones.append(seq)
    for name, ys in [('word', words), ('phone', phones)]:
        full = train(xs, ys, range(4))
        for i, key in enumerate(IDS):
            others = [j for j in range(4) if j != i]
            seen = {u for j in others for u in ys[j]}
            held = train(xs, ys, others)(xs[i])
            fitted = full(xs[i])
            print(name, key, 'length', len(ys[i]), 'seen', sum(u in seen for u in ys[i]),
                  'fit_errors', distance(ys[i], fitted), 'held_errors', distance(ys[i], held),
                  'fit', ' '.join(fitted), 'held', ' '.join(held), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
