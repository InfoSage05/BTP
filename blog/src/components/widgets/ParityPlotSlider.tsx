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
      'A linear model on log(CHF) cannot capture the curved boiling surface on Split A, and its simple global slope drifts systematically on Split C.',
  },
  {
    src: '/charts/repo/parity_slides/slide_02.png',
    model: 'Poly2 Ridge',
    target: 'log',
    summary:
      'Adding degree-2 interactions improves in-domain fit (R² = 0.847) and preserves a smooth trend past 16 MPa (R² = 0.755), outperforming every tree model on Split C.',
  },
  {
    src: '/charts/repo/parity_slides/slide_03.png',
    model: 'Poly4 Ridge',
    target: 'log',
    summary:
      'Higher-order polynomials hug the diagonal tightly inside Split A, yet degree-4 terms bend aggressively once pressure leaves the training domain.',
  },
  {
    src: '/charts/repo/parity_slides/slide_04.png',
    model: 'kNN (k=3)',
    target: 'log',
    summary:
      'Nearest-neighbor averaging nails local interpolation on Split A, then stalls at the 16 MPa boundary values on Split C because every query shares the same boundary neighbors.',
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
      'Histogram gradient boosting delivers textbook diagonal alignment on Split A and the same flat-extrapolation bias once pressure crosses 16 MPa.',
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
  const [activeIndex, setActiveIndex] = useState(5); // Start on ExtraTrees to highlight the 0.999 -> 0.434 drop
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
      className="bp-figure bp-figure-wide not-prose"
      tabIndex={0}
      onKeyDown={handleKeyDown}
      aria-label="Interactive parity plot slider comparing Split A and Split C across ten model families"
    >
      <div className="bp-figure-header">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          <span className="bp-figure-label">Figure 2.1</span>
          <span className="bp-figure-title">
            LUT Parity Plots: Split A (Random) vs. Split C (17–21 MPa)
          </span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <span className="text-xs font-medium text-[var(--bp-ink-subtle)] tabular-nums">
            {activeIndex + 1} / {count}
          </span>
          <button
            type="button"
            onClick={() => setLightboxOpen(true)}
            className="rounded-lg border border-[var(--bp-border-strong)] bg-[var(--bp-surface)] px-2.5 py-1 text-xs font-medium text-[var(--bp-ink-muted)] transition hover:border-[var(--bp-accent)] hover:text-[var(--bp-accent)] cursor-pointer"
          >
            Zoom ↗
          </button>
        </div>
      </div>

      {/* Model selector pills */}
      <div
        className="flex items-center gap-1.5 overflow-x-auto border-b border-[var(--bp-border)] bg-[var(--bp-surface-muted)] px-4 py-2.5"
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
                'shrink-0 rounded-full px-3 py-1 text-xs font-medium transition-all cursor-pointer',
                isActive
                  ? 'bg-[var(--bp-accent)] text-white shadow-sm'
                  : 'bg-[var(--bp-surface)] text-[var(--bp-ink-muted)] border border-[var(--bp-border)] hover:border-[var(--bp-accent)] hover:text-[var(--bp-accent)]',
              ].join(' ')}
            >
              {slide.model}
            </button>
          );
        })}
      </div>

      {/* Horizontal slider track */}
      <div className="relative bg-[var(--bp-surface-fig)]">
        <div className="overflow-hidden">
          <div
            className="flex transition-transform duration-300 ease-out"
            style={{ transform: `translateX(-${activeIndex * 100}%)` }}
          >
            {PARITY_SLIDES.map((slide, idx) => (
              <div
                key={slide.src}
                className="w-full shrink-0 px-4 py-5 sm:px-12"
              >
                <button
                  type="button"
                  onClick={() => {
                    setActiveIndex(idx);
                    setLightboxOpen(true);
                  }}
                  aria-label={`Zoom parity plot for ${slide.model}`}
                  className="group block w-full cursor-zoom-in overflow-hidden rounded-xl border border-slate-200/80 bg-white p-2 shadow-sm transition hover:border-[var(--bp-accent)]/60"
                >
                  <img
                    src={slide.src}
                    alt={`${slide.model} parity plot comparing random Split A and high-pressure Split C`}
                    className="mx-auto w-full max-w-[780px] h-auto object-contain"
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
          className="absolute left-2.5 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-[var(--bp-border-strong)] bg-[var(--bp-surface)]/95 text-lg text-[var(--bp-ink)] shadow-md backdrop-blur-sm transition hover:border-[var(--bp-accent)] hover:text-[var(--bp-accent)] cursor-pointer sm:left-4"
        >
          ‹
        </button>
        <button
          type="button"
          onClick={goNext}
          aria-label="Next model parity plot"
          className="absolute right-2.5 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-[var(--bp-border-strong)] bg-[var(--bp-surface)]/95 text-lg text-[var(--bp-ink)] shadow-md backdrop-blur-sm transition hover:border-[var(--bp-accent)] hover:text-[var(--bp-accent)] cursor-pointer sm:right-4"
        >
          ›
        </button>
      </div>

      {/* Caption & slide info */}
      <figcaption className="bp-figure-caption flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <strong className="font-semibold text-[var(--bp-ink)] mr-1.5">
            {current.model} ({current.target} target).
          </strong>
          {current.summary}
        </div>
        <span className="shrink-0 text-xs text-[var(--bp-ink-subtle)]">
          Use arrows or tabs to switch models
        </span>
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
