import React, { useMemo, useState } from 'react';

type Mode = 'inDist' | 'cross' | 'widened';

interface DatasetRow {
  name: string;
  inDist: number;
  cross: number;
  widened: number;
}

// Exact Table 12 values from CHF_research_paper.docx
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
  inDist: { label: 'In-Distribution (59% med.)', ratio: '1.63× upper/lower', desc: 'Calibrated on random training rows — looks safe in-sample, but misses far too often on a brand-new lab.' },
  cross: { label: 'Cross-Dataset (92% med.)', ratio: '2.18× upper/lower', desc: 'Calibrated on held-out datasets — matches the promised 90% target on unseen experimental sources.' },
  widened: { label: 'Low-Trust Widened (98% med.)', ratio: '4.08× upper/lower', desc: 'Multiplies half-width by 1 + (1 − t) so unfamiliar regimes stay conservatively safe.' },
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
      const truth = covered ? center + Math.cos(i * 2.3) * (half * 0.72) : center + (i % 2 === 0 ? half + 10 : -half - 10);
      return { i, center, half, truth, covered };
    });
  }, [coveragePct, mode]);

  return (
    <div className="not-prose my-8 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-700 dark:bg-[#131a2e] sm:p-6">
      <div className="mb-4 flex flex-col gap-3">
        <div>
          <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#e05a47]">
            interactive · uncertainty coverage (table 12)
          </div>
          <h4 className="m-0 text-base font-semibold text-slate-900 dark:text-slate-100">
            Nominal 90% Interval Coverage on Unseen Datasets
          </h4>
        </div>

        <div className="flex flex-wrap gap-2">
          {(['inDist', 'cross', 'widened'] as Mode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              className={[
                'rounded-lg border px-3 py-1.5 font-mono text-xs transition cursor-pointer',
                mode === m
                  ? m === 'inDist'
                    ? 'border-[#e05a47] bg-[#e05a47]/10 text-[#e05a47] font-semibold'
                    : 'border-[#059669] bg-[#059669]/10 text-[#059669] font-semibold'
                  : 'border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300',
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
                'rounded-full border px-2.5 py-0.5 text-[11.5px] transition cursor-pointer',
                selected === d.name
                  ? 'border-slate-900 bg-slate-900 text-white dark:border-slate-100 dark:bg-slate-100 dark:text-slate-900'
                  : 'border-slate-200 text-slate-500 hover:text-slate-900 dark:border-slate-700 dark:text-slate-400',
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
              <line x1={x} y1={y1} x2={x} y2={y2} stroke={d.covered ? '#059669' : '#e05a47'} strokeWidth="3" strokeLinecap="round" opacity="0.55" />
              <circle cx={x} cy={yt} r={d.covered ? 3.5 : 4.5} fill={d.covered ? '#059669' : '#e05a47'} />
            </g>
          );
        })}
        <text x="12" y="125" fontSize="10" fill="currentColor" opacity="0.55">
          20 representative unseen-lab points · green = inside interval · red = missed (unsafe margin!)
        </text>
      </svg>

      <div className="mt-3 flex flex-col gap-2 rounded-xl bg-slate-50 px-4 py-3 dark:bg-slate-900/60 sm:flex-row sm:items-center sm:justify-between">
        <div className="font-mono text-sm">
          <strong>{row.name}: </strong>
          <span className={coveragePct >= 90 ? 'text-[#059669] font-bold' : 'text-[#e05a47] font-bold'}>
            {coveragePct}% covered
          </span>
          <span className="ml-3 text-xs text-slate-500">({MODE_META[mode].ratio})</span>
        </div>
        <p className="m-0 text-xs text-slate-600 dark:text-slate-300 sm:max-w-sm sm:text-right">
          {MODE_META[mode].desc}
        </p>
      </div>
    </div>
  );
}
