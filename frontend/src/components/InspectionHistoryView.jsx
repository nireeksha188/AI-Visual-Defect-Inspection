import { useEffect, useState } from 'react';
import {
  Eye,
  FileSpreadsheet,
  FileText,
  History,
  Loader2,
  PlusCircle,
  Search,
  Trash2,
} from 'lucide-react';
import { inspectionApi } from '../api/client';
import { formatTimestamp } from '../utils/format';
import { InspectionTypeBadge } from './StatusBadge';

export default function InspectionHistoryView({
  onViewBatch,
  onNavigate,
  onBatchDeleted,
}) {
  const [batches, setBatches] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [typeFilter, setTypeFilter] = useState('all');
  const [error, setError] = useState('');
  const [deletingId, setDeletingId] = useState(null);
  const [exportingKey, setExportingKey] = useState(null);

  const fetchHistory = async (
    searchVal = search,
    filterVal = statusFilter,
    typeVal = typeFilter
  ) => {
    setLoading(true);
    setError('');
    try {
      const data = await inspectionApi.listInspections({
        search: searchVal || undefined,
        filter_status: filterVal,
        inspection_type: typeVal !== 'all' ? typeVal : undefined,
      });
      setBatches(data);
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to load inspection history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      fetchHistory(search, statusFilter, typeFilter);
    }, 200);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [search, statusFilter, typeFilter]);

  const handleDelete = async (e, batch) => {
    e.stopPropagation();
    const confirmed = window.confirm(
      `Delete "${batch.batch_name}" and its ${batch.total_images} stored image(s)?`
    );
    if (!confirmed) return;

    setDeletingId(batch.id);
    try {
      await inspectionApi.deleteInspection(batch.id);
      setBatches((prev) => prev.filter((item) => item.id !== batch.id));
      onBatchDeleted?.(batch.id);
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to delete batch.');
    } finally {
      setDeletingId(null);
    }
  };

  const handleExport = async (e, batch, format) => {
    e.stopPropagation();
    const key = `${batch.id}-${format}`;
    setExportingKey(key);
    setError('');
    try {
      await inspectionApi.exportInspection(batch.id, format, batch.batch_name);
    } catch (err) {
      setError(
        err?.response?.data?.detail || `Failed to export ${format.toUpperCase()} report.`
      );
    } finally {
      setExportingKey(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* Search & Filter Toolbar */}
      <div className="flex flex-col justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs sm:flex-row sm:items-center">
        <div className="relative flex-1 sm:max-w-sm">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by batch name..."
            className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 focus:border-blue-500 focus:outline-none"
          >
            <option value="all">All Models</option>
            <option value="Screw Body">Screw Body</option>
            <option value="Screw Head">Screw Head</option>
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 focus:border-blue-500 focus:outline-none"
          >
            <option value="all">All Batches</option>
            <option value="has_defects">Contains Defects (NG &gt; 0)</option>
            <option value="all_ok">Zero Defects (All OK)</option>
          </select>

          <button
            type="button"
            onClick={() => onNavigate('new')}
            className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
          >
            <PlusCircle className="h-3.5 w-3.5" />
            New Inspection
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-700">
          {error}
        </div>
      )}

      {/* History Table */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-slate-500" />
            <h2 className="text-sm font-semibold text-slate-900">
              SQLite Inspection Records
            </h2>
          </div>
          <span className="font-mono text-xs text-slate-500">
            {batches.length} {batches.length === 1 ? 'record' : 'records'}
          </span>
        </div>

        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">
            Loading inspection history...
          </div>
        ) : batches.length === 0 ? (
          <div className="p-10 text-center">
            <p className="text-sm font-semibold text-slate-800">
              No inspection records found
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Run a new inspection for Screw Body or Screw Head to see persisted predictions here.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-5 py-3">Batch</th>
                  <th className="px-4 py-3">Target Model</th>
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3">Images</th>
                  <th className="px-4 py-3">OK</th>
                  <th className="px-4 py-3">NG</th>
                  <th className="px-4 py-3">Defect Rate</th>
                  <th className="px-5 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {batches.map((batch) => (
                  <tr
                    key={batch.id}
                    onClick={() => onViewBatch(batch.id)}
                    className="cursor-pointer transition-colors hover:bg-slate-50"
                  >
                    <td className="px-5 py-3.5">
                      <p className="font-semibold text-slate-900">
                        {batch.batch_name}
                      </p>
                      <p className="font-mono text-[11px] text-slate-400">
                        ID #{batch.id} · {batch.model_file}
                      </p>
                    </td>
                    <td className="px-4 py-3.5">
                      <InspectionTypeBadge inspectionType={batch.inspection_type} />
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-600">
                      {formatTimestamp(batch.created_at)}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs font-medium text-slate-800">
                      {batch.total_images}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs font-semibold text-emerald-700">
                      {batch.ok_count}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs font-semibold text-rose-700">
                      {batch.ng_count}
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
                    <td className="px-5 py-3.5 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={exportingKey !== null}
                          onClick={(e) => handleExport(e, batch, 'csv')}
                          title="Export CSV"
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {exportingKey === `${batch.id}-csv` ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                          ) : (
                            <FileSpreadsheet className="h-3.5 w-3.5 text-emerald-600" />
                          )}
                          CSV
                        </button>
                        <button
                          type="button"
                          disabled={exportingKey !== null}
                          onClick={(e) => handleExport(e, batch, 'pdf')}
                          title="Export PDF"
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {exportingKey === `${batch.id}-pdf` ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                          ) : (
                            <FileText className="h-3.5 w-3.5 text-rose-600" />
                          )}
                          PDF
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onViewBatch(batch.id);
                          }}
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          View
                        </button>
                        <button
                          type="button"
                          disabled={deletingId === batch.id}
                          onClick={(e) => handleDelete(e, batch)}
                          title="Delete batch"
                          className="inline-flex items-center justify-center rounded-md border border-rose-200 bg-rose-50 p-1.5 text-rose-600 hover:bg-rose-100 disabled:opacity-50"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
