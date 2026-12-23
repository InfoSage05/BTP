import React, { useMemo, useState } from 'react';

type SplitId = 'splitA' | 'splitC';
type ModelId = 'extraTrees' | 'randomForest' | 'xgboost' | 'mlp' | 'ridgeDeg2' | 'gridNeural';

interface ModelMetrics {
  r2: number;
  mape: string;
  takeaway: string;
}

interface ModelDef {
  id: ModelId;
  label: string;
  color: string;
  splitA: ModelMetrics;
  splitC: ModelMetrics;
  predict: (p: number, split: SplitId) => number;
}

function physicalCHF(p: number): number {
  const rise = 1 - Math.exp(-0.55 * (p + 0.6));
  const decay = Math.pow(Math.max(0.05, 1 - Math.pow(p / 22.8, 1.55)), 0.78);
  return Math.max(240, 2950 * rise * decay);
}

const MODELS: ModelDef[] = [
  {
    id: 'extraTrees',
    label: 'Extra Trees',
    color: '#e05a47',
    splitA: { r2: 0.999, mape: '~3%', takeaway: 'On random Split A, near-twin training rows sit right next to test rows so Extra Trees looks nearly perfect.' },
    splitC: { r2: 0.434, mape: '41.9%', takeaway: 'Above 16 MPa, tree leaves freeze flat at the last training pressure and miss the real drop.' },
    predict: (p, split) => (split === 'splitA' ? physicalCHF(p) : physicalCHF(Math.min(p, 16))),
  },
  {
    id: 'randomForest',
    label: 'Random Forest',
    color: '#d97706',
    splitA: { r2: 0.999, mape: '~3%', takeaway: 'Random splits reward memorization of nearby LUT grid nodes.' },
    splitC: { r2: 0.414, mape: '43.4%', takeaway: 'Same flat-leaf plateau past 16 MPa — dangerous overprediction near critical pressure.' },
    predict: (p, split) => (split === 'splitA' ? physicalCHF(p) + 12 : physicalCHF(Math.min(p, 16)) + (p > 16 ? 35 : 0)),
  },
  {
    id: 'xgboost',
    label: 'XGBoost',
    color: '#ea580c',
    splitA: { r2: 0.999, mape: '~3%', takeaway: 'Gradient boosting excels at filling tiny gaps inside a known pressure grid.' },
    splitC: { r2: 0.434, mape: '42.1%', takeaway: 'Boosting reduces in-domain error, not the tree family inability to extrapolate.' },
    predict: (p, split) => (split === 'splitA' ? physicalCHF(p) - 10 : physicalCHF(Math.min(p, 16)) - (p > 16 ? 15 : 0)),
  },
  {
    id: 'mlp',
    label: 'MLP',
    color: '#7c3aed',
    splitA: { r2: 0.981, mape: '~7%', takeaway: 'Smooth neural curve fits the table well inside the training envelope.' },
    splitC: { r2: 0.670, mape: '39.6%', takeaway: 'MLPs can slope downward past 16 MPa, though error is still high and seed-sensitive.' },
    predict: (p, split) => (split === 'splitA' ? physicalCHF(p) + Math.sin(p * 0.9) * 35 : p <= 16 ? physicalCHF(p) : Math.max(200, physicalCHF(16) - (p - 16) * 95)),
  },
  {
    id: 'ridgeDeg2',
    label: 'Ridge deg-2',
    color: '#0284c7',
    splitA: { r2: 0.847, mape: '~15%', takeaway: 'Too stiff to hug every wiggle of the table on Split A.' },
    splitC: { r2: 0.755, mape: '35.8%', takeaway: 'Its smooth downward curve beats every single tree model on high-pressure extrapolation.' },
    predict: (p) => Math.max(240, 2240 - 13.5 * Math.pow(p - 6.6, 2)),
  },
  {
    id: 'gridNeural',
    label: 'Grid Interp + Neural',
    color: '#059669',
    splitA: { r2: 0.999, mape: '<2%', takeaway: 'Table baseline handles interpolation seamlessly.' },
    splitC: { r2: 0.847, mape: '20.4%', takeaway: 'Anchoring on grid interpolation keeps the downward physical trend intact (best PINN penalty weights were 0!).' },
    predict: (p, split) => (split === 'splitA' ? physicalCHF(p) : p <= 16 ? physicalCHF(p) : Math.max(220, physicalCHF(p) + 45)),
  },
];

const W = 680, H = 285, PL = 56, PR = 22, PT = 18, PB = 42;
const xS = (p: number) => PL + ((p - 0.1) / (21 - 0.1)) * (W - PL - PR);
const yS = (q: number) => PT + (H - PT - PB) - (q / 2700) * (H - PT - PB);
const toPath = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');

export default function ExtrapolationExplorer(): React.JSX.Element {
  const [split, setSplit] = useState<SplitId>('splitC');
  const [modelId, setModelId] = useState<ModelId>('extraTrees');

  const model = useMemo(() => MODELS.find((m) => m.id === modelId) ?? MODELS[0], [modelId]);
  const metrics = split === 'splitA' ? model.splitA : model.splitC;

  const { truthPath, predPath } = useMemo(() => {
    const t: [number, number][] = [];
    const pr: [number, number][] = [];
    for (let i = 0; i <= 84; i++) {
      const p = 0.1 + (i / 84) * 20.9;
      t.push([xS(p), yS(physicalCHF(p))]);
      pr.push([xS(p), yS(model.predict(p, split))]);
    }
    return { truthPath: toPath(t), predPath: toPath(pr) };
  }, [model, split]);

  return (
    <div className="not-prose my-8 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-700 dark:bg-[#131a2e] sm:p-6">
      <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#e05a47]">
            interactive · extrapolation lab
          </div>
          <h4 className="m-0 text-base font-semibold text-slate-900 dark:text-slate-100">
            Split A (Random) vs Split C (Train ≤ 16 MPa, Test 17–21 MPa)
          </h4>
        </div>
        <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-1 dark:border-slate-700 dark:bg-slate-900">
          {(['splitA', 'splitC'] as SplitId[]).map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setSplit(s)}
              className={[
                'rounded-lg px-3 py-1.5 font-mono text-xs transition cursor-pointer',
                split === s
                  ? 'bg-white font-semibold text-slate-900 shadow-sm dark:bg-[#1e293b] dark:text-white'
                  : 'text-slate-500 hover:text-slate-900 dark:text-slate-400',
              ].join(' ')}
            >
              {s === 'splitA' ? 'Split A (Random)' : 'Split C (Extrap.)'}
            </button>
          ))}
        </div>
      </div>

      <div className="mb-4 flex flex-wrap gap-1.5">
        {MODELS.map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => setModelId(m.id)}
            className={[
              'rounded-full border px-3 py-1 text-xs font-medium transition cursor-pointer',
              modelId === m.id
                ? 'border-[#e05a47] bg-[#e05a47]/10 text-[#e05a47]'
                : 'border-slate-200 text-slate-600 hover:border-slate-300 dark:border-slate-700 dark:text-slate-300',
            ].join(' ')}
          >
            {m.label}
          </button>
        ))}
      </div>

      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[420px] h-auto">
          {split === 'splitC' && (
            <g>
              <rect x={xS(16)} y={PT} width={xS(21) - xS(16)} height={H - PT - PB} fill="#e05a47" opacity="0.1" />
              <line x1={xS(16)} y1={PT} x2={xS(16)} y2={H - PB} stroke="#e05a47" strokeDasharray="5 4" strokeWidth="1.5" />
              <text x={xS(18.5)} y={PT + 16} textAnchor="middle" fill="#e05a47" fontSize="11" fontWeight="600">
                Unseen (17–21 MPa)
              </text>
            </g>
          )}
          {[0, 1000, 2000].map((v) => (
            <g key={v}>
              <line x1={PL} y1={yS(v)} x2={W - PR} y2={yS(v)} stroke="currentColor" opacity="0.08" />
              <text x={PL - 8} y={yS(v) + 4} textAnchor="end" fill="currentColor" opacity="0.55" fontSize="11">{v}</text>
            </g>
          ))}
          {[0, 5, 10, 16, 21].map((p) => (
            <text key={p} x={xS(p)} y={H - PB + 18} textAnchor="middle" fill="currentColor" opacity="0.55" fontSize="11">{p}</text>
          ))}
          <text x={(PL + W - PR) / 2} y={H - 6} textAnchor="middle" fill="currentColor" opacity="0.7" fontSize="11.5">
            Pressure P (MPa)
          </text>
          <text x={14} y={(PT + H - PB) / 2} textAnchor="middle" fill="currentColor" opacity="0.7" fontSize="11.5" transform={`rotate(-90 14 ${(PT + H - PB) / 2})`}>
            CHF (kW/m²) · illustrative slice
          </text>

          <path d={truthPath} fill="none" stroke="currentColor" strokeOpacity="0.45" strokeWidth="2" strokeDasharray="4 4" />
          <path d={predPath} fill="none" stroke={model.color} strokeWidth="2.8" strokeLinecap="round" />
        </svg>
      </div>

      <div className="mt-4 flex flex-col gap-2 rounded-xl bg-slate-50 px-4 py-3 dark:bg-slate-900/60 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-5 font-mono text-sm">
          <span>
            <span className="text-slate-500 dark:text-slate-400">R²: </span>
            <strong style={{ color: model.color }}>{metrics.r2.toFixed(3)}</strong>
          </span>
          <span>
            <span className="text-slate-500 dark:text-slate-400">MAPE: </span>
            <strong>{metrics.mape}</strong>
          </span>
        </div>
        <p className="m-0 text-xs text-slate-600 dark:text-slate-300 sm:max-w-md sm:text-right">
          {metrics.takeaway}
        </p>
      </div>
    </div>
  );
}
