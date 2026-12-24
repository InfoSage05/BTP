import React, { useMemo, useState } from 'react';

type Mode = 'inDist' | 'cross' | 'widened';

interface DatasetRow {
  name: string;
  inDist: number;
  cross: number;
  widened: number;
}

const DATASETS: DatasetRow[] = [
  { name: 'Median (core 6)', inDist: 59, cross: 92, widened: 98 },
  { name: 'NRC', inDist: 99, cross: 100, widened: 100 },
  { name: 'KAERI uniform', inDist: 64, cross: 91, widened: 93 },
  { name: 'KAERI non-uniform', inDist: 53, cross: 98, widened: 98 },
  { name: 'Helical coil R-123', inDist: 45, cross: 66, widened: 98 },
  { name: 'Helical coil water', inDist: 72, cross: 84, widened: 98 },
  { name: 'Straight tube R-123', inDist: 54, cross: 93, widened: 96 },
];

const MODE_META: Record<Mode, { label: string; ratio: string; desc: string }> = {
  inDist: {
    label: 'In-Distribution (59% med.)',
    ratio: '1.63× upper/lower',
    desc: 'Calibrated on random training rows: looks tight in-sample, yet misses far too often on a brand-new laboratory.',
  },
  cross: {
    label: 'Cross-Dataset (92% med.)',
    ratio: '2.18× upper/lower',
    desc: 'Calibrated on genuinely withheld datasets: meets the promised 90% target across unseen experimental sources.',
  },
  widened: {
    label: 'Low-Trust Widened (98% med.)',
    ratio: '4.08× upper/lower',
    desc: 'Scales half-width by 1 + (1 − t) so unfamiliar regimes stay conservatively safe.',
  },
};

export default function CoverageMarginExplorer(): React.JSX.Element {
  const [mode, setMode] = useState<Mode>('inDist');
  const [selected, setSelected] = useState<string>('Median (core 6)');

  const row = DATASETS.find((d) => d.name === selected) ?? DATASETS[0];
  const coveragePct = row[mode];

  const dots = useMemo(() => {
    const total = 20;
    const coveredCount = Math.round((coveragePct / 100) * total);
    return Array.from({ length: total }, (_, i) => {
      const covered = i < coveredCount;
      const center = 50 + Math.sin(i * 1.7) * 14;
      const half = mode === 'inDist' ? 12 : mode === 'cross' ? 20 : 28;
      const truth = covered
        ? center + Math.cos(i * 2.3) * (half * 0.72)
        : center + (i % 2 === 0 ? half + 10 : -half - 10);
      return { i, center, half, truth, covered };
    });
  }, [coveragePct, mode]);

  return (
    <div className="not-prose my-9 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-5 sm:p-6">
      <div className="mb-4 flex flex-col gap-3">
        <div>
          <div className="text-xs text-[var(--ink-subtle)]">Interactive coverage audit</div>
          <h4 className="mt-0.5 mb-0 text-[15px] font-semibold text-[var(--ink-strong)]">
            Nominal 90% Interval Coverage on Unseen Datasets
          </h4>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {(['inDist', 'cross', 'widened'] as Mode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              className={[
                'rounded-md border px-2.5 py-1 text-xs transition-colors cursor-pointer',
                mode === m
                  ? 'border-[var(--link)] bg-[var(--accent-soft)] text-[var(--ink-strong)] font-medium'
                  : 'border-[var(--border)] bg-transparent text-[var(--ink-muted)] hover:border-[var(--border-strong)] hover:text-[var(--ink-strong)]',
              ].join(' ')}
            >
              {MODE_META[m].label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap gap-1.5">
          {DATASETS.map((d) => (
            <button
              key={d.name}
              type="button"
              onClick={() => setSelected(d.name)}
              className={[
                'rounded-md border px-2 py-0.5 text-[11.5px] transition-colors cursor-pointer',
                selected === d.name
                  ? 'border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[var(--ink-strong)] font-medium'
                  : 'border-transparent text-[var(--ink-subtle)] hover:text-[var(--ink-strong)]',
              ].join(' ')}
            >
              {d.name}
            </button>
          ))}
        </div>
      </div>

      <svg viewBox="0 0 600 130" className="w-full h-auto">
        {dots.map((d) => {
          const x = 18 + d.i * 29;
          const y1 = 110 - (d.center - d.half);
          const y2 = 110 - (d.center + d.half);
          const yt = 110 - d.truth;
          return (
            <g key={d.i}>
              <line
                x1={x}
                y1={y1}
                x2={x}
                y2={y2}
                stroke={d.covered ? '#7aa2f7' : '#e06c75'}
                strokeWidth="3"
                strokeLinecap="round"
                opacity="0.6"
              />
              <circle
                cx={x}
                cy={yt}
                r={d.covered ? 3.5 : 4.5}
                fill={d.covered ? '#7aa2f7' : '#e06c75'}
              />
            </g>
          );
        })}
        <text x="12" y="125" fontSize="10" fill="currentColor" opacity="0.55">
          20 representative unseen-lab points · blue = inside interval · rose = missed
        </text>
      </svg>

      <div className="mt-3 flex flex-col gap-2 border-t border-[var(--border)] pt-3.5 sm:flex-row sm:items-center sm:justify-between">
        <div className="font-mono text-sm text-[var(--ink-strong)]">
          <strong>{row.name}: </strong>
          <span className={coveragePct >= 90 ? 'text-[var(--link)] font-semibold' : 'text-[#e06c75] font-semibold'}>
            {coveragePct}% covered
          </span>
          <span className="ml-2.5 text-xs text-[var(--ink-subtle)]">({MODE_META[mode].ratio})</span>
        </div>
        <p className="m-0 text-xs text-[var(--ink-muted)] sm:max-w-sm sm:text-right">
          {MODE_META[mode].desc}
        </p>
      </div>
    </div>
  );
}
