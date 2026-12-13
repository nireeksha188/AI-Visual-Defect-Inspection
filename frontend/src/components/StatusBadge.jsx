import { CheckCircle2, AlertTriangle, Cpu, Wrench } from 'lucide-react';

export function PredictionBadge({ prediction, size = 'md' }) {
  const isOk = prediction === 'OK';
  const sizeClasses =
    size === 'sm'
      ? 'px-2 py-0.5 text-xs gap-1'
      : 'px-2.5 py-1 text-xs font-semibold gap-1.5';

  return (
    <span
      className={`inline-flex items-center rounded-md border font-semibold tracking-wide ${sizeClasses} ${
        isOk
          ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
          : 'border-rose-200 bg-rose-50 text-rose-700'
      }`}
    >
      {isOk ? (
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
      ) : (
        <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-600" />
      )}
      {isOk ? 'OK · PASS' : 'NG · DEFECT'}
    </span>
  );
}

export function ModelModeBadge({ mode, compact = false }) {
  const isReady = mode === 'resnet18';
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
        isReady
          ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
          : 'border-rose-200 bg-rose-50 text-rose-700'
      }`}
    >
      <Cpu
        className={`h-3.5 w-3.5 ${
          isReady ? 'text-emerald-600' : 'text-rose-600'
        }`}
      />
      {isReady
        ? compact
          ? 'ResNet-18'
          : 'ResNet-18 Active'
        : compact
        ? 'Model Unavailable'
        : 'Model Unavailable'}
    </span>
  );
}

export function InspectionTypeBadge({ inspectionType }) {
  const isHead = inspectionType === 'Screw Head';
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-medium ${
        isHead
          ? 'border-indigo-200 bg-indigo-50 text-indigo-700'
          : 'border-sky-200 bg-sky-50 text-sky-700'
      }`}
    >
      <Wrench className="h-3 w-3 shrink-0" />
      {inspectionType || 'Screw Body'}
    </span>
  );
}

export function KpiCard({ title, value, subtitle, icon: Icon, tone = 'slate' }) {
  const toneMap = {
    slate: 'bg-slate-100 text-slate-700',
    blue: 'bg-blue-50 text-blue-600',
    emerald: 'bg-emerald-50 text-emerald-600',
    rose: 'bg-rose-50 text-rose-600',
    amber: 'bg-amber-50 text-amber-600',
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs transition-shadow hover:shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            {title}
          </p>
          <p className="mt-2 text-3xl font-bold tracking-tight text-slate-900 tabular-nums">
            {value}
          </p>
          {subtitle && (
            <p className="mt-1.5 text-xs text-slate-500">{subtitle}</p>
          )}
        </div>
        {Icon && (
          <div
            className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ${
              toneMap[tone] || toneMap.slate
            }`}
          >
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </div>
  );
}
