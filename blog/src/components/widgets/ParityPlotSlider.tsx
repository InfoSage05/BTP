import React, { useState, useCallback } from 'react';
import ChartLightbox from './ChartLightbox';

export interface ParitySlide {
  src: string;
  model: string;
  target: 'log' | 'raw';
  summary: string;
}

const PARITY_SLIDES: ParitySlide[] = [
  {
    src: '/charts/repo/parity_slides/slide_01.png',
    model: 'Linear',
    target: 'log',
    summary:
      'A linear model on log(CHF) cannot capture the curved boiling surface on Split A, and its global slope drifts systematically on Split C.',
  },
  {
    src: '/charts/repo/parity_slides/slide_02.png',
    model: 'Poly2 Ridge',
    target: 'log',
    summary:
      'Degree-2 interactions improve in-domain fit (R² = 0.847) and preserve a smooth downward trend past 16 MPa (R² = 0.755), beating every tree model on Split C.',
  },
  {
    src: '/charts/repo/parity_slides/slide_03.png',
    model: 'Poly4 Ridge',
    target: 'log',
    summary:
      'Higher-order polynomials hug the diagonal closely inside Split A, yet degree-4 terms bend aggressively once pressure leaves the training domain.',
  },
  {
    src: '/charts/repo/parity_slides/slide_04.png',
    model: 'kNN (k=3)',
    target: 'log',
    summary:
      'Nearest-neighbor averaging nails local interpolation on Split A, then stalls at the 16 MPa boundary values on Split C.',
  },
  {
    src: '/charts/repo/parity_slides/slide_05.png',
    model: 'Random Forest',
    target: 'raw',
    summary:
      'Near-perfect R² = 0.999 on random Split A, followed by a sharp drop to R² = 0.414 on Split C as constant leaf predictions over-predict high-pressure CHF.',
  },
  {
    src: '/charts/repo/parity_slides/slide_06.png',
    model: 'ExtraTrees',
    target: 'raw',
    summary:
      'Matches Random Forest at R² = 0.999 on Split A, then peels away above 16 MPa (R² = 0.434, MAPE 41.9%) because tree leaves freeze past the training cutoff.',
  },
  {
    src: '/charts/repo/parity_slides/slide_07.png',
    model: 'XGBoost',
    target: 'raw',
    summary:
      'Boosted trees achieve R² = 0.999 on Split A, yet suffer the exact same leaf-clamping collapse on Split C (R² = 0.434, MAPE 42.1%).',
  },
  {
    src: '/charts/repo/parity_slides/slide_08.png',
    model: 'LightGBM',
    target: 'raw',
    summary:
      'Histogram gradient boosting delivers tight diagonal alignment on Split A and the same flat-extrapolation bias once pressure crosses 16 MPa.',
  },
  {
    src: '/charts/repo/parity_slides/slide_09.png',
    model: 'GPR (Matérn 5/2)',
    target: 'log',
    summary:
      'Smooth kernel interpolation fits Split A cleanly, while predictions revert toward the prior mean as test points move away from the 16 MPa support.',
  },
  {
    src: '/charts/repo/parity_slides/slide_10.png',
    model: 'MLP',
    target: 'log',
    summary:
      'A neural network continues its learned slope past 16 MPa (Split C R² = 0.670 vs. 0.434 for trees), though spread still widens without a physical anchor.',
  },
];

export default function ParityPlotSlider(): React.JSX.Element {
  const [activeIndex, setActiveIndex] = useState(5);
  const [lightboxOpen, setLightboxOpen] = useState(false);

  const count = PARITY_SLIDES.length;
  const goPrev = useCallback(() => setActiveIndex((i) => (i - 1 + count) % count), [count]);
  const goNext = useCallback(() => setActiveIndex((i) => (i + 1) % count), [count]);

  const current = PARITY_SLIDES[activeIndex];

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      goPrev();
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      goNext();
    }
  };

  return (
    <figure
      className="eh-figure not-prose focus:outline-none"
      tabIndex={0}
      onKeyDown={handleKeyDown}
      aria-label="Interactive parity plot slider comparing Split A and Split C across ten model families"
    >
      <div className="eh-figure-head">
        <div className="min-w-0">
          <span className="eh-figure-meta">Figure 2.1</span>
          <span className="eh-figure-title">
            LUT Parity Plots: Split A (Random) vs. Split C (17–21 MPa)
          </span>
        </div>
        <div className="flex items-center gap-3 shrink-0 text-xs text-[var(--ink-subtle)]">
          <span className="tabular-nums">{activeIndex + 1} / {count}</span>
          <button
            type="button"
            onClick={() => setLightboxOpen(true)}
            className="bg-transparent border-0 p-0 text-xs text-[var(--ink-subtle)] hover:text-[var(--link)] transition-colors cursor-pointer"
          >
            Zoom ↗
          </button>
        </div>
      </div>

      {/* Minimal model selector tabs */}
      <div
        className="mb-2.5 flex items-center gap-1 overflow-x-auto pb-1"
        role="tablist"
        aria-label="Select model family"
      >
        {PARITY_SLIDES.map((slide, idx) => {
          const isActive = idx === activeIndex;
          return (
            <button
              key={slide.model}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => setActiveIndex(idx)}
              className={[
                'shrink-0 rounded-md px-2.5 py-1 text-xs transition-colors cursor-pointer border',
                isActive
                  ? 'border-[var(--link)] bg-[var(--accent-soft)] text-[var(--ink-strong)] font-medium'
                  : 'border-transparent bg-transparent text-[var(--ink-muted)] hover:text-[var(--ink-strong)] hover:border-[var(--border-strong)]',
              ].join(' ')}
            >
              {slide.model}
            </button>
          );
        })}
      </div>

      {/* Horizontal slider frame */}
      <div className="relative eh-figure-frame !p-0">
        <div className="overflow-hidden">
          <div
            className="flex transition-transform duration-300 ease-out"
            style={{ transform: `translateX(-${activeIndex * 100}%)` }}
          >
            {PARITY_SLIDES.map((slide, idx) => (
              <div
                key={slide.src}
                className="w-full shrink-0 px-3 py-4 sm:px-10"
              >
                <button
                  type="button"
                  onClick={() => {
                    setActiveIndex(idx);
                    setLightboxOpen(true);
                  }}
                  aria-label={`Zoom parity plot for ${slide.model}`}
                  className="block w-full cursor-zoom-in border-0 bg-transparent p-0"
                >
                  <img
                    src={slide.src}
                    alt={`${slide.model} parity plot comparing random Split A and high-pressure Split C`}
                    className="mx-auto w-full max-w-[760px] h-auto object-contain"
                    loading={idx === 5 ? 'eager' : 'lazy'}
                  />
                </button>
              </div>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={goPrev}
          aria-label="Previous model parity plot"
          className="absolute left-2 top-1/2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-slate-300/80 bg-white/95 text-base text-slate-700 shadow-sm hover:border-slate-500 hover:text-slate-950 cursor-pointer sm:left-3"
        >
          ‹
        </button>
        <button
          type="button"
          onClick={goNext}
          aria-label="Next model parity plot"
          className="absolute right-2 top-1/2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-slate-300/80 bg-white/95 text-base text-slate-700 shadow-sm hover:border-slate-500 hover:text-slate-950 cursor-pointer sm:right-3"
        >
          ›
        </button>
      </div>

      <figcaption className="eh-figure-caption">
        <span className="font-medium text-[var(--ink-strong)] mr-1.5">
          {current.model} ({current.target} target).
        </span>
        {current.summary}
      </figcaption>

      <ChartLightbox
        isOpen={lightboxOpen}
        src={current.src}
        title={`${current.model} (${current.target} target): Split A vs. Split C Parity Plot`}
        caption={current.summary}
        onClose={() => setLightboxOpen(false)}
      />
    </figure>
  );
}
