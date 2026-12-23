import React, { useState, useCallback } from 'react';
import ChartLightbox from './ChartLightbox';

export interface BenchmarkSlide {
  src: string;
  title: string;
  caption: string;
}

export interface BenchmarkCarouselProps {
  slides?: BenchmarkSlide[];
  className?: string;
}

const DEFAULT_SLIDES: BenchmarkSlide[] = [
  {
    src: '/charts/repo/r2_comparison_bar_chart.png',
    title: 'Split A vs Split C R² Collapse (Repo Figure)',
    caption: 'Tree models score ~0.999 on random Split A, then plunge on high-pressure extrapolation (Split C, 17–21 MPa).',
  },
  {
    src: '/charts/repo/parity_plots_split_A_vs_C.png',
    title: 'Parity Plots: Random Split A vs Extrapolation Split C',
    caption: 'Direct visual comparison showing how predictions hug the diagonal in-domain and peel away above 16 MPa.',
  },
  {
    src: '/charts/repo/split_C_slice_plot.png',
    title: 'High-Pressure Slice Plot (Split C)',
    caption: 'Predicted CHF versus pressure past the 16 MPa training cutoff.',
  },
  {
    src: '/charts/repo/model_r2_comparison.png',
    title: 'Model R² Comparison Across Benchmarks',
    caption: 'Comparing baseline and physics-informed models across the evaluation suite.',
  },
  {
    src: '/charts/repo/model_mape_comparison.png',
    title: 'Model MAPE Comparison',
    caption: 'Percentage error comparison illustrating why relative error matters for reactor safety margins.',
  },
];

export default function BenchmarkCarousel({
  slides = DEFAULT_SLIDES,
  className = '',
}: BenchmarkCarouselProps): React.JSX.Element {
  const [activeIndex, setActiveIndex] = useState(0);
  const [lightboxOpen, setLightboxOpen] = useState(false);

  const count = slides.length;
  const goPrev = useCallback(() => setActiveIndex((p) => (p - 1 + count) % count), [count]);
  const goNext = useCallback(() => setActiveIndex((p) => (p + 1) % count), [count]);

  const currentSlide = slides[activeIndex];

  return (
    <div
      className={[
        'not-prose my-8 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-700 dark:bg-[#131a2e]',
        className,
      ].join(' ')}
    >
      <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3 dark:border-slate-700/70 sm:px-5">
        <div className="min-w-0">
          <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#e05a47]">
            Chart {activeIndex + 1} of {count}
          </div>
          <h4 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100 sm:text-base m-0">
            {currentSlide.title}
          </h4>
        </div>
        <button
          type="button"
          onClick={() => setLightboxOpen(true)}
          className="ml-3 shrink-0 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700 transition hover:border-[#e05a47] hover:text-[#e05a47] dark:border-slate-600 dark:bg-slate-800 dark:text-slate-200 cursor-pointer"
        >
          zoom ↗
        </button>
      </div>

      <div className="relative">
        <div className="overflow-hidden">
          <div
            className="flex transition-transform duration-300 ease-out"
            style={{ transform: `translateX(-${activeIndex * 100}%)` }}
          >
            {slides.map((slide, idx) => (
              <div
                key={`${slide.src}-${idx}`}
                className="w-full shrink-0 bg-slate-50 px-4 py-5 dark:bg-slate-900/40 sm:px-8"
              >
                <button
                  type="button"
                  onClick={() => {
                    setActiveIndex(idx);
                    setLightboxOpen(true);
                  }}
                  aria-label={`Expand ${slide.title}`}
                  className="group block w-full cursor-zoom-in overflow-hidden rounded-xl border border-slate-200 bg-white p-2 shadow-sm transition hover:border-[#e05a47]/60 dark:border-slate-700 dark:bg-slate-900"
                >
                  <img
                    src={slide.src}
                    alt={slide.title}
                    className="mx-auto max-h-[380px] w-full object-contain"
                    loading={idx === 0 ? 'eager' : 'lazy'}
                  />
                </button>
              </div>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={goPrev}
          aria-label="Previous chart"
          className="absolute left-2 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-slate-200 bg-white/95 text-lg text-slate-700 shadow-md hover:border-[#e05a47] hover:text-[#e05a47] dark:border-slate-600 dark:bg-slate-800/95 dark:text-slate-100 cursor-pointer sm:left-3"
        >‹</button>
        <button
          type="button"
          onClick={goNext}
          aria-label="Next chart"
          className="absolute right-2 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-slate-200 bg-white/95 text-lg text-slate-700 shadow-md hover:border-[#e05a47] hover:text-[#e05a47] dark:border-slate-600 dark:bg-slate-800/95 dark:text-slate-100 cursor-pointer sm:right-3"
        >›</button>
      </div>

      <div className="flex flex-col items-center gap-3 border-t border-slate-100 px-4 py-3 text-center dark:border-slate-700/70 sm:px-6">
        <p className="m-0 max-w-2xl text-xs leading-relaxed text-slate-600 dark:text-slate-300 sm:text-sm">
          {currentSlide.caption}
        </p>
        <div className="flex items-center gap-1.5" role="tablist" aria-label="Chart slides">
          {slides.map((slide, idx) => (
            <button
              key={`dot-${slide.title}-${idx}`}
              type="button"
              role="tab"
              aria-selected={idx === activeIndex}
              aria-label={`Slide ${idx + 1}: ${slide.title}`}
              onClick={() => setActiveIndex(idx)}
              className={[
                'h-2 rounded-full transition-all duration-200 cursor-pointer',
                idx === activeIndex
                  ? 'w-6 bg-[#e05a47]'
                  : 'w-2 bg-slate-300 hover:bg-slate-400 dark:bg-slate-600',
              ].join(' ')}
            />
          ))}
        </div>
      </div>

      <ChartLightbox
        isOpen={lightboxOpen}
        src={currentSlide.src}
        title={currentSlide.title}
        caption={currentSlide.caption}
        onClose={() => setLightboxOpen(false)}
      />
    </div>
  );
}
