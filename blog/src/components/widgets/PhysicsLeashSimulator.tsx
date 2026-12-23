import React, { useMemo, useState } from 'react';

interface Preset {
  id: string;
  label: string;
  trust: number;
  baseline: number;
  rawLogCorrection: number;
  note: string;
}

const PRESETS: Preset[] = [
  {
    id: 'water-ref',
    label: 'Water Tube (10 MPa ref)',
    trust: 0.92,
    baseline: 3085,
    rawLogCorrection: -0.065,
    note: 'Paper reference case (G=2000, D=8 mm, L=1 m, 200°C): Katto–Ohno 3,085 → Anchored 2,892 kW/m² (−6%).',
  },
  {
    id: 'coil-water',
    label: 'Helical Coil Water',
    trust: 0.45,
    baseline: 1120,
    rawLogCorrection: 0.52,
    note: 'Mid-trust regime: the leash narrows moderately so the ML correction helps without overshooting.',
  },
  {
    id: 'unseen-r123',
    label: 'Unseen Fluid (R-123)',
    trust: 0.0,
    baseline: 185,
    rawLogCorrection: 1.85,
    note: 'Unseen fluid flags u_f = 1 → trust drops to 0.00! The leash snaps shut to 1.5×, blocking a huge ML blow-up.',
  },
];

const BOUND_MIN = 1.5;
const BOUND_MAX = 10.0;

export default function PhysicsLeashSimulator(): React.JSX.Element {
  const [trust, setTrust] = useState(0.92);
  const [rawLog, setRawLog] = useState(-0.065);
  const [baseline, setBaseline] = useState(3085);
  const [activePreset, setActivePreset] = useState('water-ref');

  const calc = useMemo(() => {
    const capLog = Math.log(BOUND_MIN) + trust * (Math.log(BOUND_MAX) - Math.log(BOUND_MIN));
    const capFactor = Math.exp(capLog);
    const clippedLog = Math.max(-capLog, Math.min(capLog, rawLog));
    const rawFactor = Math.exp(rawLog);
    const clippedFactor = Math.exp(clippedLog);
    const finalChf = baseline * clippedFactor;
    const unclippedChf = baseline * rawFactor;
    const wasClipped = Math.abs(rawLog) > capLog + 1e-4;
    return { capFactor, rawFactor, clippedFactor, finalChf, unclippedChf, wasClipped };
  }, [trust, rawLog, baseline]);

  const applyPreset = (p: Preset) => {
    setActivePreset(p.id);
    setTrust(p.trust);
    setRawLog(p.rawLogCorrection);
    setBaseline(p.baseline);
  };

  return (
    <div className="not-prose my-8 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-700 dark:bg-[#131a2e] sm:p-6">
      <div className="mb-4">
        <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#e05a47]">
          interactive · trust leash simulator
        </div>
        <h4 className="m-0 text-base font-semibold text-slate-900 dark:text-slate-100">
          Senior Engineer (Katto–Ohno) + Junior on a Leash (ExtraTrees)
        </h4>
      </div>

      <div className="mb-5 flex flex-wrap gap-2">
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => applyPreset(p)}
            className={[
              'rounded-full border px-3 py-1 text-xs font-medium transition cursor-pointer',
              activePreset === p.id
                ? 'border-[#2563eb] bg-[#2563eb]/10 text-[#2563eb] dark:text-blue-300'
                : 'border-slate-200 text-slate-600 hover:border-slate-300 dark:border-slate-700 dark:text-slate-300',
            ].join(' ')}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="grid gap-5 sm:grid-cols-2">
        <label className="block">
          <div className="mb-1 flex justify-between text-xs font-medium">
            <span>Trust Score <code>t</code></span>
            <span className="font-mono text-[#059669]">{trust.toFixed(2)} (max leash: {calc.capFactor.toFixed(2)}×)</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={trust}
            onChange={(e) => { setActivePreset(''); setTrust(parseFloat(e.target.value)); }}
            className="w-full accent-[#059669]"
          />
          <div className="flex justify-between font-mono text-[10px] text-slate-400">
            <span>0.00 (unseen → 1.5×)</span>
            <span>1.00 (familiar → 10×)</span>
          </div>
        </label>

        <label className="block">
          <div className="mb-1 flex justify-between text-xs font-medium">
            <span>Raw ML Suggestion <code>f(π)</code></span>
            <span className="font-mono text-[#7c3aed]">{calc.rawFactor.toFixed(2)}×</span>
          </div>
          <input
            type="range"
            min={-2.3}
            max={2.3}
            step={0.05}
            value={rawLog}
            onChange={(e) => { setActivePreset(''); setRawLog(parseFloat(e.target.value)); }}
            className="w-full accent-[#7c3aed]"
          />
          <div className="flex justify-between font-mono text-[10px] text-slate-400">
            <span>0.10× (−90%)</span>
            <span>1.00× (0%)</span>
            <span>10.0× (+900%)</span>
          </div>
        </label>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3 dark:border-blue-900/60 dark:bg-blue-950/30">
          <div className="font-mono text-[10.5px] uppercase text-blue-700 dark:text-blue-300">Katto–Ohno Anchor B</div>
          <div className="mt-1 font-mono text-xl font-bold text-slate-900 dark:text-white">
            {baseline.toLocaleString()} <span className="text-xs font-normal">kW/m²</span>
          </div>
        </div>
        <div className="rounded-xl border border-purple-200 bg-purple-50/70 p-3 dark:border-purple-900/60 dark:bg-purple-950/30">
          <div className="font-mono text-[10.5px] uppercase text-purple-700 dark:text-purple-300">
            {calc.wasClipped ? 'Leash Engaged!' : 'Applied Factor'}
          </div>
          <div className="mt-1 font-mono text-xl font-bold text-slate-900 dark:text-white">
            {calc.clippedFactor.toFixed(2)}×
          </div>
          {calc.wasClipped && (
            <div className="font-mono text-[10.5px] text-[#e05a47]">
              clipped from {calc.rawFactor.toFixed(2)}× ({Math.round(calc.unclippedChf).toLocaleString()} kW/m²)
            </div>
          )}
        </div>
        <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3 dark:border-emerald-900/60 dark:bg-emerald-950/30">
          <div className="font-mono text-[10.5px] uppercase text-emerald-700 dark:text-emerald-300">Final Anchored CHF</div>
          <div className="mt-1 font-mono text-xl font-bold text-slate-900 dark:text-white">
            {Math.round(calc.finalChf).toLocaleString()} <span className="text-xs font-normal">kW/m²</span>
          </div>
        </div>
      </div>

      {activePreset && (
        <p className="mt-3 mb-0 text-xs text-slate-500 dark:text-slate-400">
          {PRESETS.find((p) => p.id === activePreset)?.note}
        </p>
      )}
    </div>
  );
}
