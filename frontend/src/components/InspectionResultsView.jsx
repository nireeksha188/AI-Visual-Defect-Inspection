import { useState } from 'react';
import {
  ArrowLeft,
  CheckCircle2,
  Clock,
  FileSpreadsheet,
  FileText,
  Flame,
  Loader2,
  Maximize2,
  PlusCircle,
  X,
  XCircle,
} from 'lucide-react';
import { inspectionApi, resolveImageUrl } from '../api/client';
import { formatTimestamp } from '../utils/format';
import {
  InspectionTypeBadge,
  ModelModeBadge,
  PredictionBadge,
} from './StatusBadge';

export default function InspectionResultsView({
  batch,
  loading,
  onNavigate,
  onBackToHistory,
}) {
  const [filter, setFilter] = useState('ALL');
  const [selectedItem, setSelectedItem] = useState(null);
  const [showCardHeatmaps, setShowCardHeatmaps] = useState(true);
  const [exportingFormat, setExportingFormat] = useState(null);
  const [exportError, setExportError] = useState('');

  const handleExport = async (format) => {
    if (!batch) return;
    setExportingFormat(format);
    setExportError('');
    try {
      await inspectionApi.exportInspection(batch.id, format, batch.batch_name);
    } catch (err) {
      setExportError(
        err?.response?.data?.detail || `Failed to export ${format.toUpperCase()} report.`
      );
    } finally {
      setExportingFormat(null);
    }
  };

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-slate-200 bg-white text-sm text-slate-500">
        Loading inspection results...
      </div>
    );
  }

  if (!batch) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center shadow-xs">
        <p className="text-base font-semibold text-slate-900">
          No Inspection Batch Selected
        </p>
        <p className="mt-1 text-sm text-slate-500">
          Run a new inspection or pick a previous batch from Inspection History.
        </p>
        <div className="mt-5 flex justify-center gap-3">
          <button
            type="button"
            onClick={() => onNavigate('new')}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700"
          >
            <PlusCircle className="h-4 w-4" />
            New Inspection
          </button>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50"
          >
            View History
          </button>
        </div>
      </div>
    );
  }

  const items = batch.items || [];
  const hasAnyHeatmap = items.some((item) => Boolean(item.heatmap_url));
  const filteredItems = items.filter((item) => {
    if (filter === 'OK') return item.prediction === 'OK';
    if (filter === 'NG') return item.prediction === 'NG';
    return true;
  });

  const okPct =
    batch.total_images > 0
      ? ((batch.ok_count / batch.total_images) * 100).toFixed(1)
      : '0.0';

  return (
    <div className="space-y-6">
      {/* Header & Actions */}
      <div className="flex flex-col justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:flex-row sm:items-center">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={onBackToHistory}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              History
            </button>
            <h2 className="text-lg font-bold text-slate-900">
              {batch.batch_name}
            </h2>
            <InspectionTypeBadge inspectionType={batch.inspection_type} />
            <ModelModeBadge mode={batch.model_mode} compact />
          </div>
          <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-slate-500">
            <span className="font-mono">Batch #{batch.id}</span>
            <span>·</span>
            <span className="font-mono text-slate-700">{batch.model_file}</span>
            <span>·</span>
            <span>{formatTimestamp(batch.created_at)}</span>
            {batch.notes && (
              <>
                <span>·</span>
                <span className="text-slate-700">{batch.notes}</span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 shadow-xs">
            <button
              type="button"
              disabled={exportingFormat !== null}
              onClick={() => handleExport('csv')}
              className="inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-100 disabled:opacity-50"
            >
              {exportingFormat === 'csv' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
              ) : (
                <FileSpreadsheet className="h-3.5 w-3.5 text-emerald-600" />
              )}
              Export CSV
            </button>
            <div className="my-1 w-px bg-slate-200" />
            <button
              type="button"
              disabled={exportingFormat !== null}
              onClick={() => handleExport('pdf')}
              className="inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-100 disabled:opacity-50"
            >
              {exportingFormat === 'pdf' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
              ) : (
                <FileText className="h-3.5 w-3.5 text-rose-600" />
              )}
              Export PDF
            </button>
          </div>

          <button
            type="button"
            onClick={() => onNavigate('new')}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700"
          >
            <PlusCircle className="h-4 w-4" />
            New Inspection
          </button>
        </div>
      </div>

      {exportError && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs font-medium text-rose-700">
          {exportError}
        </div>
      )}

      {/* Batch Summary Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Total Inspected
          </p>
          <p className="mt-1.5 text-2xl font-bold text-slate-900 tabular-nums">
            {batch.total_images}
          </p>
        </div>

        <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-4 shadow-xs">
          <p className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
            OK (Acceptable)
          </p>
          <p className="mt-1.5 flex items-baseline gap-2 text-2xl font-bold text-emerald-800 tabular-nums">
            {batch.ok_count}
            <span className="text-xs font-medium text-emerald-700">({okPct}%)</span>
          </p>
        </div>

        <div className="rounded-xl border border-rose-200 bg-rose-50/60 p-4 shadow-xs">
          <p className="text-xs font-semibold uppercase tracking-wider text-rose-700">
            NG (Defective)
          </p>
          <p className="mt-1.5 flex items-baseline gap-2 text-2xl font-bold text-rose-800 tabular-nums">
            {batch.ng_count}
            <span className="text-xs font-medium text-rose-700">
              ({batch.defect_rate.toFixed(1)}%)
            </span>
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Batch Status
          </p>
          <div className="mt-2 flex items-center gap-2">
            {batch.ng_count === 0 ? (
              <span className="inline-flex items-center gap-1.5 text-sm font-bold text-emerald-700">
                <CheckCircle2 className="h-5 w-5 text-emerald-600" />
                Zero Defects
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 text-sm font-bold text-rose-700">
                <XCircle className="h-5 w-5 text-rose-600" />
                Defects Detected
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Filter & Heatmap Toggle Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-xs">
            {[
              { key: 'ALL', label: `All (${items.length})` },
              { key: 'OK', label: `OK (${batch.ok_count})` },
              { key: 'NG', label: `NG (${batch.ng_count})` },
            ].map((tab) => (
              <button
                key={tab.key}
                type="button"
                onClick={() => setFilter(tab.key)}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${filter === tab.key
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                  }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {hasAnyHeatmap && (
            <button
              type="button"
              onClick={() => setShowCardHeatmaps((prev) => !prev)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors shadow-xs ${showCardHeatmaps
                  ? 'border-amber-300 bg-amber-50 text-amber-800'
                  : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                }`}
            >
              <Flame className="h-3.5 w-3.5 text-amber-600" />
              {showCardHeatmaps ? 'Defect Focus Overlay: ON' : 'Defect Focus Overlay: OFF'}
            </button>
          )}
        </div>

        <span className="font-mono text-xs text-slate-500">
          PyTorch ResNet-18 · {batch.model_file}
        </span>
      </div>

      {/* Image Predictions Grid */}
      {filteredItems.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          No images match the selected filter ({filter}).
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {filteredItems.map((item) => {
            const confPct = (item.confidence * 100).toFixed(1);
            const isOk = item.prediction === 'OK';
            const hasHeatmap = Boolean(item.heatmap_url);
            const displayUrl =
              !isOk && hasHeatmap && showCardHeatmaps
                ? item.heatmap_url
                : item.image_url;

            return (
              <div
                key={item.id}
                className={`overflow-hidden rounded-xl border bg-white shadow-xs transition-shadow hover:shadow-md ${isOk ? 'border-slate-200' : 'border-rose-200'
                  }`}
              >
                <div
                  onClick={() => setSelectedItem(item)}
                  className="group relative aspect-4/3 cursor-pointer overflow-hidden bg-slate-100"
                >
                  <img
                    src={resolveImageUrl(displayUrl)}
                    alt={item.filename}
                    className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                  />
                  <div className="absolute left-2.5 top-2.5 flex flex-wrap items-center gap-1.5">
                    <PredictionBadge prediction={item.prediction} size="sm" />
                    {!isOk && hasHeatmap && showCardHeatmaps && (
                      <span className="inline-flex items-center gap-1 rounded-md bg-slate-900/85 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                        <Flame className="h-3 w-3" />
                        {item.defect_location || item.defect_region || 'Defect Focus'}
                      </span>
                    )}
                  </div>
                  <div className="absolute bottom-2 right-2 rounded-md bg-slate-900/70 p-1.5 text-white opacity-0 transition-opacity group-hover:opacity-100">
                    <Maximize2 className="h-3.5 w-3.5" />
                  </div>
                </div>

                <div className="p-4">
                  <p
                    className="truncate text-sm font-semibold text-slate-900"
                    title={item.filename}
                  >
                    {item.filename}
                  </p>

                  {!isOk && item.defect_label && (
                    <p
                      className="mt-1 truncate rounded bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700"
                      title={item.defect_label}
                    >
                      {item.defect_label}
                    </p>
                  )}

                  {/* Confidence Bar */}
                  <div className="mt-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-500">Confidence</span>
                      <span className="font-mono font-semibold text-slate-800">
                        {confPct}%
                      </span>
                    </div>
                    <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full ${isOk ? 'bg-emerald-500' : 'bg-rose-500'
                          }`}
                        style={{ width: `${Math.min(100, item.confidence * 100)}%` }}
                      />
                    </div>
                  </div>

                  <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 font-mono text-[11px] text-slate-500">
                    <span>
                      {item.image_width}×{item.image_height}px
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3" />
                      {item.inference_time_ms.toFixed(1)} ms
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Image Lightbox Modal */}
      {selectedItem && (
        <div
          onClick={() => setSelectedItem(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className={`max-h-[90vh] w-full overflow-hidden rounded-2xl bg-white shadow-2xl ${selectedItem.heatmap_url ? 'max-w-4xl' : 'max-w-2xl'
              }`}
          >
            <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3.5">
              <div className="flex min-w-0 items-center gap-3">
                <PredictionBadge prediction={selectedItem.prediction} />
                <span className="truncate text-sm font-semibold text-slate-900">
                  {selectedItem.filename}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setSelectedItem(null)}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {selectedItem.heatmap_url ? (
              <div className="bg-slate-900 p-4">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="flex flex-col items-center">
                    <span className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                      Original Image
                    </span>
                    <img
                      src={resolveImageUrl(selectedItem.image_url)}
                      alt={selectedItem.filename}
                      className="max-h-[50vh] rounded-lg object-contain"
                    />
                  </div>
                  <div className="flex flex-col items-center">
                    <span className="mb-2 inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-amber-300">
                      <Flame className="h-3.5 w-3.5" />
                      Pinpointed Defect Marker
                    </span>
                    <img
                      src={resolveImageUrl(selectedItem.heatmap_url)}
                      alt={`${selectedItem.filename} defect heatmap`}
                      className="max-h-[50vh] rounded-lg object-contain"
                    />
                  </div>
                </div>
                <div className="mt-3 flex flex-col items-center gap-1.5 text-center">
                  {selectedItem.defect_label && (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-400/40 bg-rose-500/20 px-3 py-0.5 text-xs font-semibold text-rose-200">
                      {selectedItem.defect_label}
                    </span>
                  )}
                  <p className="text-xs text-slate-300">
                    Multi-layer Grad-CAM++ masked to the screw body isolates the peak anomaly; the{' '}
                    <span className="font-semibold text-amber-300">Defect Focus</span> target box and crosshair pinpoint the exact defect spot
                    {selectedItem.defect_location
                      ? ` (${selectedItem.defect_location}${
                          selectedItem.hotspot_coverage_pct != null
                            ? `, ${selectedItem.hotspot_coverage_pct.toFixed(1)}% area`
                            : ''
                        })`
                      : ''}
                    .
                  </p>
                </div>
              </div>
            ) : (
              <div className="flex max-h-[60vh] items-center justify-center bg-slate-900 p-4">
                <img
                  src={resolveImageUrl(selectedItem.image_url)}
                  alt={selectedItem.filename}
                  className="max-h-[55vh] rounded-lg object-contain"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-4 bg-slate-50 px-5 py-4 text-xs sm:grid-cols-6">
              <div>
                <p className="text-slate-500">Confidence</p>
                <p className="mt-0.5 font-mono font-semibold text-slate-900">
                  {(selectedItem.confidence * 100).toFixed(2)}%
                </p>
              </div>
              <div>
                <p className="text-slate-500">Defect Score (NG)</p>
                <p className="mt-0.5 font-mono font-semibold text-slate-900">
                  {(selectedItem.defect_score * 100).toFixed(2)}%
                </p>
              </div>
              <div>
                <p className="text-slate-500">Diagnosis</p>
                <p
                  className="mt-0.5 truncate font-semibold text-slate-900"
                  title={selectedItem.defect_label || '—'}
                >
                  {selectedItem.defect_label || '—'}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Pinpointed Location</p>
                <p className="mt-0.5 font-mono font-semibold text-slate-900">
                  {selectedItem.defect_location || selectedItem.defect_region || '—'}
                  {selectedItem.hotspot_coverage_pct != null
                    ? ` (${selectedItem.hotspot_coverage_pct.toFixed(1)}%)`
                    : ''}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Resolution</p>
                <p className="mt-0.5 font-mono font-semibold text-slate-900">
                  {selectedItem.image_width} × {selectedItem.image_height}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Inference Time</p>
                <p className="mt-0.5 font-mono font-semibold text-slate-900">
                  {selectedItem.inference_time_ms.toFixed(2)} ms
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}