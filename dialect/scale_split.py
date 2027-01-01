def subset(labels, pool, dev, test, size):
    """Keep the original shuffled order and the two related clips together."""
    assert size in (12,24,36)
    train = pool[:size]
    assert len(set(train)) == size and not set(train).intersection(dev+test)
    assert (239 in train) == (240 in train)
    assert dev == [22,35,30,5,230] and test == [10,4,11,37,234]
    vocab = sorted(set(''.join(labels[i] for i in train)))
    stats = dict(train_ids=train, dev_ids=dev, test_ids=test, size=size)
    for name, ids in [('dev',dev), ('test',test)]:
        chars = ''.join(labels[i] for i in ids)
        stats[name+'_unseen'] = sum(c not in vocab for c in chars)
    # Batch size 4. Validate every 18 updates, stop at 90.
    interval = 72 // size
    assert interval * size == 72
    return train,vocab,stats,interval
