"""Balance launch order with fresh processes (ABBA) and repeat identical cold requests."""
from statistics import median

if __package__:
    from . import protocol, run, speed
else:
    import protocol
    import run
    import speed


def schedule(modes, labels):
    for mode in modes:
        order = labels if mode == 'plain' else labels[::-1]
        for label in order + order[::-1]:
            yield label, mode


def analyse(trials, modes, labels):
    actual = [(t['label'], t['mode']) for t in trials]
    protocol.require(actual == list(schedule(modes, labels)), 'incomplete or unbalanced trial order')
    result = speed.compare(trials)
    summary = {}
    for mode in modes:
        groups = {label: speed.rates([t for t in trials if t['label'] == label and t['mode'] == mode])
                  for label in labels}
        summary[mode] = {}
        for metric in groups['bloodflow']:
            samples = {name: data[metric] for name, data in groups.items()}
            medians = {name: median(values) for name, values in samples.items()}
            entry = {'tps': samples, 'median_tps': medians}
            if 'reference' in medians:
                entry['delta_percent'] = 100 * (medians['bloodflow'] / medians['reference'] - 1)
            summary[mode][metric] = entry
    return dict(result, summary=summary)


def main():
    args = run.options(__doc__, paired=True)
    path = args.output / 'paired.json'
    path.unlink(missing_ok=True)
    report = run.metadata(args)
    trials = []
    for label, mode in schedule(args.modes, args.labels):
        trials.append(run.trial(args, label, mode, f'paired-{len(trials)}-{label}-{mode}'))
    report.update(analyse(trials, args.modes, args.labels), trials=trials)
    protocol.save(path, report)
    print('Results:', path)


if __name__ == '__main__':
    main()
