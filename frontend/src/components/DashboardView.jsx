import {
  Activity,
  AlertOctagon,
  ArrowRight,
  CheckCircle2,
  Layers,
  Percent,
  PlusCircle,
  RefreshCw,
} from 'lucide-react';
import { resolveImageUrl } from '../api/client';
import { formatTimestamp } from '../utils/format';
import {
  InspectionTypeBadge,
  KpiCard,
  ModelModeBadge,
  PredictionBadge,
} from './StatusBadge';

export default function DashboardView({
  dashboard,
  loading,
  error,
  onNavigate,
  onViewBatch,
  onReloadModel,
  reloadingModel,
}) {
  if (loading && !dashboard) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-slate-200 bg-white">
        <div className="flex items-center gap-3 text-sm text-slate-500">
          <RefreshCw className="h-4 w-4 animate-spin text-blue-600" />
          Loading inspection telemetry...
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        <p className="font-semibold">Could not load dashboard metrics</p>
        <p className="mt-1 text-rose-700">{error}</p>
      </div>
    );
  }

  const stats = dashboard || {
    total_batches: 0,
    total_inspections: 0,
    accepted_products: 0,
    defective_products: 0,
    defect_percentage: 0,
    ok_percentage: 0,
    avg_confidence: 0,
    model_status: { mode: 'resnet18', loaded: false, message: '', device: 'cpu', models: {} },
    recent_batches: [],
    recent_items: [],
  };

  const isLoaded = Boolean(stats.model_status?.loaded);
  const modelsMap = stats.model_status?.models || {};

  return (
    <div className="space-y-6">
      {/* Top Action Banner */}
      <div className="flex flex-col justify-between gap-4 rounded-xl border border-slate-200 bg-white p-6 shadow-xs sm:flex-row sm:items-center">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-900">
              Quality Control Overview
            </h2>
            <ModelModeBadge mode={stats.model_status?.mode} />
          </div>
          <p className="mt-1 text-sm text-slate-500">
            Real-time ResNet-18 fastener defect monitoring across{' '}
            <span className="font-medium text-slate-700">
              {stats.total_batches}
            </span>{' '}
            recorded inspection {stats.total_batches === 1 ? 'batch' : 'batches'}.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('new')}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors hover:bg-blue-700"
        >
          <PlusCircle className="h-4 w-4" />
          New Inspection
        </button>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          title="Total Inspections"
          value={stats.total_inspections.toLocaleString()}
          subtitle={`Across ${stats.total_batches} batch runs`}
          icon={Layers}
          tone="blue"
        />
        <KpiCard
          title="Accepted Products (OK)"
          value={stats.accepted_products.toLocaleString()}
          subtitle={`${stats.ok_percentage.toFixed(1)}% pass yield`}
          icon={CheckCircle2}
          tone="emerald"
        />
        <KpiCard
          title="Defective Products (NG)"
          value={stats.defective_products.toLocaleString()}
          subtitle="Flagged for rejection / rework"
          icon={AlertOctagon}
          tone="rose"
        />
        <KpiCard
          title="Defect Percentage"
          value={`${stats.defect_percentage.toFixed(1)}%`}
          subtitle={
            stats.total_inspections > 0
              ? `Avg confidence ${stats.avg_confidence.toFixed(1)}%`
              : 'No inspections recorded yet'
          }
          icon={Percent}
          tone={stats.defect_percentage > 25 ? 'rose' : 'amber'}
        />
      </div>

      {/* Model Engine Status + Quality Yield Strip */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Overall Production Yield (OK vs NG)
            </h3>
            <span className="font-mono text-xs text-slate-500">
              {stats.accepted_products} OK / {stats.defective_products} NG
            </span>
          </div>

          <div className="mt-4 h-3.5 w-full overflow-hidden rounded-full bg-slate-100">
            {stats.total_inspections > 0 ? (
              <div className="flex h-full w-full">
                <div
                  className="bg-emerald-500 transition-all duration-500"
                  style={{ width: `${stats.ok_percentage}%` }}
                />
                <div
                  className="bg-rose-500 transition-all duration-500"
                  style={{ width: `${stats.defect_percentage}%` }}
                />
              </div>
            ) : (
              <div className="h-full w-0" />
            )}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
                Acceptable ({stats.ok_percentage.toFixed(1)}%)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
                Defective ({stats.defect_percentage.toFixed(1)}%)
              </span>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('analytics')}
              className="inline-flex items-center gap-1 font-medium text-blue-600 hover:text-blue-700"
            >
              View detailed charts
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div
          className={`rounded-xl border p-5 shadow-xs ${
            isLoaded
              ? 'border-emerald-200 bg-emerald-50/50'
              : 'border-rose-200 bg-rose-50/60'
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                AI Inference Engine
              </p>
              <p className="mt-1 text-sm font-semibold text-slate-900">
                PyTorch ResNet-18 ({stats.model_status?.device || 'cpu'})
              </p>
            </div>
            <button
              type="button"
              onClick={onReloadModel}
              disabled={reloadingModel}
              title="Reload .pth weights from backend/models/"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${reloadingModel ? 'animate-spin' : ''}`}
              />
              Reload
            </button>
          </div>

          <div className="mt-3 space-y-1.5 text-xs">
            {['Screw Body', 'Screw Head'].map((target) => {
              const info = modelsMap[target];
              const ready = Boolean(info?.loaded);
              return (
                <div
                  key={target}
                  className="flex items-center justify-between rounded-md bg-white/80 px-2.5 py-1.5 border border-slate-200/70"
                >
                  <span className="font-medium text-slate-800">{target}</span>
                  <span
                    className={`font-mono text-[11px] font-semibold ${
                      ready ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {info?.model_file || '—'} · {ready ? 'READY' : 'ERROR'}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Recent Inspection Activity */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white shadow-xs xl:col-span-2">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-slate-500" />
              <h3 className="text-sm font-semibold text-slate-900">
                Recent Inspection Batches
              </h3>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('history')}
              className="text-xs font-medium text-blue-600 hover:text-blue-700"
            >
              View all history
            </button>
          </div>

          {stats.recent_batches.length === 0 ? (
            <div className="p-8 text-center">
              <p className="text-sm font-medium text-slate-700">
                No inspection batches recorded yet
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Upload Screw Body or Screw Head images to run real ResNet-18 quality inspection.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('new')}
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
              >
                <PlusCircle className="h-3.5 w-3.5" />
                Start First Inspection
              </button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-5 py-3">Batch</th>
                    <th className="px-4 py-3">Target</th>
                    <th className="px-4 py-3">Images</th>
                    <th className="px-4 py-3">OK / NG</th>
                    <th className="px-4 py-3">Defect %</th>
                    <th className="px-4 py-3">Date</th>
                    <th className="px-5 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {stats.recent_batches.map((batch) => (
                    <tr
                      key={batch.id}
                      onClick={() => onViewBatch(batch.id)}
                      className="cursor-pointer transition-colors hover:bg-slate-50"
                    >
                      <td className="px-5 py-3.5">
                        <div className="font-medium text-slate-900">
                          {batch.batch_name}
                        </div>
                        <div className="font-mono text-[11px] text-slate-400">
                          #{batch.id} · {batch.model_file}
                        </div>
                      </td>
                      <td className="px-4 py-3.5">
                        <InspectionTypeBadge inspectionType={batch.inspection_type} />
                      </td>
                      <td className="px-4 py-3.5 font-mono text-xs text-slate-700">
                        {batch.total_images}
                      </td>
                      <td className="px-4 py-3.5">
                        <div className="flex items-center gap-2 text-xs font-medium">
                          <span className="text-emerald-700">{batch.ok_count} OK</span>
                          <span className="text-slate-300">/</span>
                          <span className="text-rose-700">{batch.ng_count} NG</span>
                        </div>
                      </td>
                      <td className="px-4 py-3.5">
                        <span
                          className={`inline-flex rounded-md px-2 py-0.5 font-mono text-xs font-semibold ${
                            batch.defect_rate > 0
                              ? 'bg-rose-50 text-rose-700'
                              : 'bg-emerald-50 text-emerald-700'
                          }`}
                        >
                          {batch.defect_rate.toFixed(1)}%
                        </span>
                      </td>
                      <td className="px-4 py-3.5 text-xs text-slate-500">
                        {formatTimestamp(batch.created_at)}
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        <span className="text-xs font-semibold text-blue-600">
                          Inspect →
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Recent Individual Captures */}
        <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="border-b border-slate-100 px-5 py-4">
            <h3 className="text-sm font-semibold text-slate-900">
              Latest Fastener Predictions
            </h3>
          </div>
          {stats.recent_items.length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-500">
              Recent item predictions will appear here after your first inspection.
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {stats.recent_items.slice(0, 6).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onViewBatch(item.batch_id)}
                  className="flex w-full items-center gap-3 px-4 py-3 text-left transition-colors hover:bg-slate-50"
                >
                  <img
                    src={resolveImageUrl(item.image_url)}
                    alt={item.filename}
                    className="h-11 w-11 shrink-0 rounded-lg border border-slate-200 bg-slate-100 object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-medium text-slate-900">
                      {item.filename}
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                      {(item.confidence * 100).toFixed(1)}% conf · Batch #{item.batch_id}
                    </p>
                  </div>
                  <PredictionBadge prediction={item.prediction} size="sm" />
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
