import React, { useState } from 'react';
import {
  useFloating,
  autoUpdate,
  offset,
  flip,
  shift,
  useHover,
  useClick,
  useFocus,
  useDismiss,
  useRole,
  useInteractions,
  FloatingPortal,
} from '@floating-ui/react';

export interface TermProps {
  children?: React.ReactNode;
  term?: string;
  definition: React.ReactNode;
  className?: string;
}

export default function Term({
  children,
  term,
  definition,
  className = '',
}: TermProps): React.JSX.Element {
  const [isOpen, setIsOpen] = useState(false);

  const { refs, floatingStyles, context } = useFloating({
    open: isOpen,
    onOpenChange: setIsOpen,
    placement: 'top',
    whileElementsMounted: autoUpdate,
    middleware: [
      offset(8),
      flip({ fallbackAxisSideDirection: 'start', padding: 12 }),
      shift({ padding: 12 }),
    ],
  });

  const hover = useHover(context, {
    move: false,
    delay: { open: 100, close: 150 },
  });
  const click = useClick(context, { toggle: true });
  const focus = useFocus(context);
  const dismiss = useDismiss(context, { escapeKey: true });
  const role = useRole(context, { role: 'tooltip' });

  const { getReferenceProps, getFloatingProps } = useInteractions([
    hover,
    click,
    focus,
    dismiss,
    role,
  ]);

  const label = children ?? term;
  const heading = term ?? (typeof children === 'string' ? children : undefined);

  return (
    <>
      <button
        type="button"
        ref={refs.setReference}
        {...getReferenceProps()}
        className={[
          'inline cursor-help border-b border-dotted border-current bg-transparent p-0 font-inherit transition-colors duration-150 focus:outline-none focus-visible:rounded-sm focus-visible:ring-2 focus-visible:ring-[#e05a47]/60',
          isOpen
            ? 'border-[#e05a47] text-[#e05a47]'
            : 'hover:border-[#e05a47] hover:text-[#e05a47]',
          className,
        ].join(' ')}
      >
        {label}
      </button>

      {isOpen && (
        <FloatingPortal>
          <div
            ref={refs.setFloating}
            style={floatingStyles}
            {...getFloatingProps()}
            className="z-50 max-w-xs rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm leading-relaxed text-slate-700 shadow-lg dark:border-slate-700 dark:bg-[#161d31] dark:text-slate-200 sm:max-w-sm"
          >
            {heading && (
              <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-[#e05a47]">
                {heading}
              </div>
            )}
            <div className="text-[13px] leading-5">{definition}</div>
          </div>
        </FloatingPortal>
      )}
    </>
  );
}
