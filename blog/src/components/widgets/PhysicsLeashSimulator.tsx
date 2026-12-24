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
    note: 'Reference case (G=2000, D=8 mm, L=1 m, 200°C): Katto–Ohno 3,085 → Anchored 2,892 kW/m² (−6%).',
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
    note: 'Unseen fluid flags u_f = 1 → trust drops to 0.00. The leash tightens to 1.5×, blocking a large ML blow-up.',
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
    <div className="not-prose my-9 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-5 sm:p-6">
      <div className="mb-4">
        <div className="text-xs text-[var(--ink-subtle)]">Interactive simulator</div>
        <h4 className="mt-0.5 mb-0 text-[15px] font-semibold text-[var(--ink-strong)]">
          Physics Anchor (Katto–Ohno) + Trust-Leashed Correction (ExtraTrees)
        </h4>
      </div>

      <div className="mb-5 flex flex-wrap gap-1.5">
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => applyPreset(p)}
            className={[
              'rounded-md border px-2.5 py-1 text-xs transition-colors cursor-pointer',
              activePreset === p.id
                ? 'border-[var(--link)] bg-[var(--accent-soft)] text-[var(--ink-strong)] font-medium'
                : 'border-[var(--border)] bg-transparent text-[var(--ink-muted)] hover:border-[var(--border-strong)] hover:text-[var(--ink-strong)]',
            ].join(' ')}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="grid gap-5 sm:grid-cols-2">
        <label className="block">
          <div className="mb-1.5 flex justify-between text-xs text-[var(--ink-muted)]">
            <span>Trust score <code className="font-mono text-[var(--ink-strong)]">t</code></span>
            <span className="font-mono text-[var(--link)]">
              {trust.toFixed(2)} (cap: {calc.capFactor.toFixed(2)}×)
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={trust}
            onChange={(e) => { setActivePreset(''); setTrust(parseFloat(e.target.value)); }}
            className="w-full accent-[var(--link)]"
          />
          <div className="mt-1 flex justify-between font-mono text-[10.5px] text-[var(--ink-subtle)]">
            <span>0.00 (unseen → 1.5×)</span>
            <span>1.00 (familiar → 10×)</span>
          </div>
        </label>

        <label className="block">
          <div className="mb-1.5 flex justify-between text-xs text-[var(--ink-muted)]">
            <span>Raw ML suggestion <code className="font-mono text-[var(--ink-strong)]">f(π)</code></span>
            <span className="font-mono text-[var(--ink-strong)]">{calc.rawFactor.toFixed(2)}×</span>
          </div>
          <input
            type="range"
            min={-2.3}
            max={2.3}
            step={0.05}
            value={rawLog}
            onChange={(e) => { setActivePreset(''); setRawLog(parseFloat(e.target.value)); }}
            className="w-full accent-[var(--link)]"
          />
          <div className="mt-1 flex justify-between font-mono text-[10.5px] text-[var(--ink-subtle)]">
            <span>0.10× (−90%)</span>
            <span>1.00× (0%)</span>
            <span>10.0× (+900%)</span>
          </div>
        </label>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-3 border-t border-[var(--border)] pt-4 sm:grid-cols-3">
        <div className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] p-3">
          <div className="text-[11px] text-[var(--ink-subtle)]">Katto–Ohno baseline B</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[var(--ink-strong)]">
            {baseline.toLocaleString()} <span className="text-xs font-normal text-[var(--ink-muted)]">kW/m²</span>
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] p-3">
          <div className="text-[11px] text-[var(--ink-subtle)]">
            {calc.wasClipped ? 'Leash engaged' : 'Applied multiplier'}
          </div>
          <div className="mt-1 font-mono text-lg font-semibold text-[var(--ink-strong)]">
            {calc.clippedFactor.toFixed(2)}×
          </div>
          {calc.wasClipped && (
            <div className="mt-0.5 font-mono text-[10.5px] text-[var(--warm)]">
              clipped from {calc.rawFactor.toFixed(2)}× ({Math.round(calc.unclippedChf).toLocaleString()} kW/m²)
            </div>
          )}
        </div>

        <div className="rounded-md border border-[var(--border-strong)] bg-[var(--surface-subtle)] p-3">
          <div className="text-[11px] text-[var(--link)]">Final anchored CHF</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[var(--ink-strong)]">
            {Math.round(calc.finalChf).toLocaleString()} <span className="text-xs font-normal text-[var(--ink-muted)]">kW/m²</span>
          </div>
        </div>
      </div>

      {activePreset && (
        <p className="mt-3.5 mb-0 text-xs leading-relaxed text-[var(--ink-muted)]">
          {PRESETS.find((p) => p.id === activePreset)?.note}
        </p>
      )}
    </div>
  );
}
