"""Run13: python run13.py <zs_NNN.wav folder>. Times in ms; 16 kHz mono."""
import sys
import wave
from pathlib import Path

import numpy as np

from run11 import read, units

WORDS = ('nang', 'man', '去', '好')
LENGTH = 120


def audio(path):
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 16000, 2)
        return np.frombuffer(f.readframes(f.getnframes()), '<i2').astype(float)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def describe(x, starts):
    # Ten 25-ms frames, 10-ms hop. Log mel spectrum, mean over time.
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)
    batch = frames[16*(np.asarray(starts)[:, None]+10*np.arange(10))]
    power = abs(np.fft.rfft(batch*np.hanning(400), 512))**2
    hz = np.fft.rfftfreq(512, 1/16000)[:, None]
    edges = 700*(np.geomspace(1, 1+8000/700, 34)-1)
    a, b, c = edges[:-2], edges[1:-1], edges[2:]
    filters = np.maximum(0, np.minimum((hz-a)/(b-a), (c-hz)/(c-b)))
    z = np.log(1 + power @ filters).mean(1)
    return normalize(z-z.mean(1, keepdims=True))


def main(folder):
    texts = {r['录音编号']: units(r['去注原词'].replace('咩', 'man'))
             for r in read('原词索引.csv')}
    waves = {k: audio(folder/(k+'.wav')) for k in texts}
    rows = read('Run13-片段.csv')
    keys = np.array([r['录音编号'] for r in rows])
    starts = np.array([int(r['起点毫秒']) for r in rows])
    labels = np.array([(WORDS+('其他',)).index(r['标签']) for r in rows])
    assert list(np.bincount(labels)) == [7, 7, 7, 7, 24]
    for k, t, y in zip(keys, starts, labels):
        assert 30 <= t and (t+LENGTH+30)*16 <= len(waves[k])
        assert (WORDS[y] in texts[k] if y < 4 else not set(WORDS).intersection(texts[k]))
    print('sources', len(set(keys[labels < 4])), len(set(keys[labels == 4])))
    offsets = [-30, 0, 30]
    feats = np.stack([describe(waves[k], t+np.array(offsets)) for k, t in zip(keys, starts)])
    train = feats[:, 1]

    def model(exclude):
        keep = (keys != exclude) & (labels < 4)
        sums = np.array([train[keep & (labels == j)].sum(0) for j in range(4)])
        # Estimate acceptance floor on training clips only, omitting self.
        own = normalize(sums[labels[keep]] - train[keep])
        cutoff = np.quantile((own*train[keep]).sum(1), .10)
        return normalize(sums), cutoff

    tables = np.zeros((3, 5, 5), int)
    forced = np.zeros((3, 4, 4), int)
    for k, y, z in zip(keys, labels, feats):
        centers, threshold = model(k)
        score = z @ centers.T
        for i, pred in enumerate(score.argmax(1)):
            if y < 4:
                forced[i, y, pred] += 1
            tables[i, y, pred if score[i, pred] >= threshold else 4] += 1
    for i, shift in enumerate(offsets):
        print('offset', shift, 'closed', np.trace(forced[i]), 'with rejection',
              np.trace(tables[i, :4, :4]), 'false positives', 24-tables[i, 4, 4])
        if not shift:
            print(forced[i], tables[i], sep='\n')

    # Exploratory second model: balanced ridge, including negative examples.
    def ridge(exclude):
        keep = keys != exclude
        y = np.eye(5)[labels[keep]]
        x = np.column_stack((train[keep], np.ones(len(y))))
        weights = (y @ (7/y.sum(0)))[:, None]
        reg = np.eye(x.shape[1])*.1
        reg[-1, -1] = 0
        return np.linalg.solve(x.T @ (weights*x)+reg, x.T @ (weights*y))

    mixed = np.zeros((3, 5, 5), int)
    for k, y, z in zip(keys, labels, feats):
        pred = (np.column_stack((z, np.ones(len(z)))) @ ridge(k)).argmax(1)
        for i, label in enumerate(pred):
            mixed[i, y, label] += 1
    for shift, table in zip(offsets, mixed):
        print('ridge', shift, np.trace(table[:4, :4]), 'false positives', 24-table[4, 4])
        if not shift:
            print(table)

    # No cut hints: scan every 20 ms. Each column is a separate presence test.
    scores, truth, decisions = [], [], []
    margins, calibrated = [], []
    windows = {k: describe(x, np.arange(0, len(x)//16-LENGTH+1, 20))
               for k, x in waves.items()}
    for k, z in windows.items():
        centers, threshold = model(k)
        peak = (z @ centers.T).max(0)
        raw = np.column_stack((z, np.ones(len(z)))) @ ridge(k)
        margins.append(np.array([(raw[:, j]-np.delete(raw, j, axis=1).max(1)).max()
                                 for j in range(4)]))
        # In each outer fold estimate the 90th percentile of absent-clip maxima.
        # Do not use any held-out audio or label to compute the thresholds.
        absent = [[(u @ centers[j]).max() for key, u in windows.items()
                   if key != k and word not in texts[key]]
                  for j, word in enumerate(WORDS)]
        calibrated.append([p > np.quantile(a, .90) for p, a in zip(peak, absent)])
        scores.append(peak)
        truth.append([w in texts[k] for w in WORDS])
        decisions.append(peak >= threshold)
    report(centers_name="prototype", scores=scores, truth=truth, decisions=decisions)
    report("clip-calibrated", scores, truth, calibrated)
    report("ridge", margins, truth, np.array(margins) > 0)


def report(centers_name, scores, truth, decisions):
    print(centers_name)
    for word, s, y, d in zip(WORDS, np.array(scores).T, np.array(truth).T,
                             np.array(decisions).T):
        diff = s[y, None]-s[~y]
        auc = (diff > 0).mean()+.5*(diff == 0).mean()
        print(word, 'positive', sum(d & y), sum(y), 'negative', sum(d & ~y),
              sum(~y), 'AUC', round(auc, 3))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
