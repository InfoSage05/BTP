import React, { useEffect, useState } from 'react';

export interface ChartLightboxProps {
  isOpen: boolean;
  src: string;
  title?: string;
  caption?: string;
  alt?: string;
  onClose: () => void;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.25;

export default function ChartLightbox({
  isOpen,
  src,
  title,
  caption,
  alt,
  onClose,
}: ChartLightboxProps): React.JSX.Element | null {
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    if (!isOpen) return;
    setZoom(1);
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
      else if (event.key === '+' || event.key === '=') {
        setZoom((p) => Math.min(MAX_ZOOM, Number((p + ZOOM_STEP).toFixed(2))));
      } else if (event.key === '-') {
        setZoom((p) => Math.max(MIN_ZOOM, Number((p - ZOOM_STEP).toFixed(2))));
      } else if (event.key === '0') setZoom(1);
    };
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.body.style.overflow = prev;
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title ?? alt ?? 'Expanded chart view'}
      className="fixed inset-0 z-50 flex flex-col bg-slate-950/90 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-4 py-3 text-slate-100 sm:px-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="min-w-0 flex-1">
          {title && <h3 className="truncate text-sm font-semibold text-white">{title}</h3>}
          {caption && <p className="truncate text-xs text-slate-300">{caption}</p>}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((p) => Math.max(MIN_ZOOM, Number((p - ZOOM_STEP).toFixed(2))))}
            disabled={zoom <= MIN_ZOOM}
            aria-label="Zoom out"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-white/10 text-base text-white hover:bg-white/20 disabled:opacity-40"
          >−</button>
          <span className="min-w-[3.25rem] text-center font-mono text-xs">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            onClick={() => setZoom((p) => Math.min(MAX_ZOOM, Number((p + ZOOM_STEP).toFixed(2))))}
            disabled={zoom >= MAX_ZOOM}
            aria-label="Zoom in"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-white/10 text-base text-white hover:bg-white/20 disabled:opacity-40"
          >+</button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            aria-label="Reset zoom"
            className="ml-1 flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-white/10 text-sm text-white hover:bg-white/20"
          >↻</button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close lightbox"
            className="ml-2 flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--bp-accent)] text-lg text-white hover:bg-[var(--bp-accent-hover)] cursor-pointer"
          >×</button>
        </div>
      </div>

      <div className="flex flex-1 items-center justify-center overflow-auto p-4 sm:p-8" onClick={onClose}>
        <div
          className="inline-block rounded-lg bg-white p-2 shadow-2xl transition-transform duration-150 dark:bg-slate-900"
          style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
          onClick={(e) => e.stopPropagation()}
        >
          <img
            src={src}
            alt={alt ?? title ?? 'Paper chart'}
            className="max-h-[76vh] max-w-[90vw] object-contain"
            draggable={false}
          />
        </div>
      </div>
    </div>
  );
}
