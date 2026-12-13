import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  ImagePlus,
  Loader2,
  Play,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react';
import { inspectionApi } from '../api/client';

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];

const INSPECTION_TARGETS = [
  {
    id: 'Screw Body',
    title: 'Screw Body',
    modelFile: 'body_model.pth',
    description: 'Inspects shaft threads, shank surface, and body integrity.',
  },
  {
    id: 'Screw Head',
    title: 'Screw Head',
    modelFile: 'head_model.pth',
    description: 'Inspects drive recess, head crown, and chamfer defects.',
  },
];

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function NewInspectionView({ modelStatus, onInspectionComplete }) {
  const fileInputRef = useRef(null);
  const [inspectionType, setInspectionType] = useState('Screw Body');
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [batchName, setBatchName] = useState('');
  const [notes, setNotes] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState('');
  const [limitWarning, setLimitWarning] = useState('');

  const maxImages = modelStatus?.max_images_per_batch ?? 100;
  const overLimit = selectedFiles.length > maxImages;

  // Clean up object URLs on unmount
  const previewsRef = useRef([]);
  useEffect(() => {
    previewsRef.current = selectedFiles;
  }, [selectedFiles]);

  useEffect(() => {
    return () => {
      previewsRef.current.forEach((entry) => URL.revokeObjectURL(entry.previewUrl));
    };
  }, []);

  const addFiles = (fileList) => {
    setError('');
    setLimitWarning('');
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;

    const validEntries = [];
    const rejected = [];

    incoming.forEach((file) => {
      const extOk = /\.(jpe?g|png|bmp|webp)$/i.test(file.name);
      if (ACCEPTED_TYPES.includes(file.type) || extOk) {
        validEntries.push({
          id: `${file.name}-${file.size}-${file.lastModified}-${Math.random()}`,
          file,
          previewUrl: URL.createObjectURL(file),
        });
      } else {
        rejected.push(file.name);
      }
    });

    if (rejected.length > 0) {
      setError(
        `Skipped unsupported file(s): ${rejected.join(', ')}. Use JPG, PNG, BMP, or WEBP.`
      );
    }

    if (validEntries.length > 0) {
      const availableSlots = Math.max(0, maxImages - selectedFiles.length);
      const accepted = validEntries.slice(0, availableSlots);
      const excess = validEntries.slice(availableSlots);

      if (excess.length > 0) {
        excess.forEach((entry) => URL.revokeObjectURL(entry.previewUrl));
        setLimitWarning(
          `Maximum ${maxImages} images allowed per batch. ${excess.length} excess image(s) were not added.`
        );
      }

      if (accepted.length > 0) {
        setSelectedFiles((prev) => [...prev, ...accepted]);
      }
    }
  };

  const removeFile = (id) => {
    setLimitWarning('');
    setSelectedFiles((prev) => {
      const target = prev.find((item) => item.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((item) => item.id !== id);
    });
  };

  const clearAll = () => {
    selectedFiles.forEach((item) => URL.revokeObjectURL(item.previewUrl));
    setSelectedFiles([]);
    setError('');
    setLimitWarning('');
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    addFiles(e.dataTransfer.files);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (selectedFiles.length === 0) {
      setError('Please select at least one fastener image to inspect.');
      return;
    }
    if (overLimit) {
      setLimitWarning(
        `Maximum ${maxImages} images allowed per batch. Please remove ${
          selectedFiles.length - maxImages
        } image(s) before running inspection.`
      );
      return;
    }

    setSubmitting(true);
    setUploadProgress(0);
    setError('');

    try {
      const result = await inspectionApi.runInspection(
        selectedFiles.map((entry) => entry.file),
        {
          inspectionType,
          batchName,
          notes,
          onUploadProgress: (evt) => {
            if (evt.total) {
              setUploadProgress(Math.round((evt.loaded / evt.total) * 100));
            }
          },
        }
      );

      clearAll();
      setBatchName('');
      setNotes('');
      onInspectionComplete(result);
    } catch (err) {
      const detail =
        err?.response?.data?.detail ||
        err?.message ||
        'Inspection request failed. Ensure the FastAPI backend is running.';
      setError(detail);
    } finally {
      setSubmitting(false);
      setUploadProgress(0);
    }
  };

  const selectedModelMeta = modelStatus?.models?.[inspectionType];
  const selectedModelLoaded = selectedModelMeta ? selectedModelMeta.loaded : true;
  const activeTarget =
    INSPECTION_TARGETS.find((t) => t.id === inspectionType) ||
    INSPECTION_TARGETS[0];

  return (
    <div className="space-y-6">
      <form onSubmit={handleSubmit} className="space-y-6">
        {/* Step 1: Target Model & Batch Metadata */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-base font-semibold text-slate-900">
            1. Select Inspection Target & Batch Details
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Choose which trained PyTorch ResNet-18 model to run on your uploaded fastener images.
          </p>

          {/* Screw Body vs Screw Head Selector */}
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {INSPECTION_TARGETS.map((target) => {
              const isSelected = inspectionType === target.id;
              const info = modelStatus?.models?.[target.id];
              const isReady = info ? info.loaded : true;
              return (
                <button
                  key={target.id}
                  type="button"
                  onClick={() => setInspectionType(target.id)}
                  className={`flex items-start justify-between gap-3 rounded-xl border p-4 text-left transition-all ${
                    isSelected
                      ? 'border-blue-600 bg-blue-50/60 ring-2 ring-blue-600/15'
                      : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/70'
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <Cpu
                        className={`h-4 w-4 ${
                          isSelected ? 'text-blue-600' : 'text-slate-500'
                        }`}
                      />
                      <span className="text-sm font-semibold text-slate-900">
                        {target.title}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600">{target.description}</p>
                    <p className="font-mono text-[11px] text-slate-500">
                      Model: {target.modelFile} · 224×224
                    </p>
                  </div>

                  <span
                    className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                      isReady
                        ? 'bg-emerald-100 text-emerald-700'
                        : 'bg-rose-100 text-rose-700'
                    }`}
                  >
                    <CheckCircle2 className="h-3 w-3" />
                    {isReady ? 'Loaded' : 'Missing'}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label
                htmlFor="batch-name"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                Batch / Lot Name (Optional)
              </label>
              <input
                id="batch-name"
                type="text"
                value={batchName}
                onChange={(e) => setBatchName(e.target.value)}
                placeholder={`e.g. ${inspectionType} Lot #A-14`}
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
              />
            </div>

            <div>
              <label
                htmlFor="batch-notes"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                Inspection Notes (Optional)
              </label>
              <input
                id="batch-notes"
                type="text"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="e.g. Line 2 conveyor camera capture"
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
              />
            </div>
          </div>
        </div>

        {/* Step 2: Drag & Drop Upload Zone */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                2. Upload {inspectionType} Images
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Supports single or multiple images (.jpg, .jpeg, .png, .bmp, .webp)
              </p>
            </div>
            {selectedFiles.length > 0 && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <ImagePlus className="h-3.5 w-3.5" />
                  Add More
                </button>
                <button
                  type="button"
                  onClick={clearAll}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear All
                </button>
              </div>
            )}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".jpg,.jpeg,.png,.bmp,.webp,image/*"
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = '';
            }}
            className="hidden"
          />

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                fileInputRef.current?.click();
              }
            }}
            className={`mt-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors ${
              isDragging
                ? 'border-blue-500 bg-blue-50/70'
                : 'border-slate-300 bg-slate-50/60 hover:border-blue-400 hover:bg-slate-50'
            }`}
          >
            <div className="flex h-12 w-12 items-center justify-center rounded-full bg-blue-50 text-blue-600">
              <UploadCloud className="h-6 w-6" />
            </div>
            <p className="mt-3 text-sm font-semibold text-slate-800">
              Drop fastener images here, or{' '}
              <span className="text-blue-600 underline">browse files</span>
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Select 1 image for single inspection or multiple images for batch inspection
            </p>
          </div>

          {error && (
            <div className="mt-4 flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-700">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          {(limitWarning || overLimit) && (
            <div className="mt-4 flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs font-medium text-amber-800">
              <AlertCircle className="h-4 w-4 shrink-0 text-amber-600" />
              {limitWarning ||
                `Maximum ${maxImages} images allowed per batch. Remove ${
                  selectedFiles.length - maxImages
                } image(s) to proceed.`}
            </div>
          )}

          {/* Previews Grid */}
          {selectedFiles.length > 0 && (
            <div className="mt-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Queued for {inspectionType} Inspection
                </p>
                <span
                  className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-xs font-semibold ${
                    overLimit
                      ? 'border-rose-200 bg-rose-50 text-rose-700'
                      : selectedFiles.length === maxImages
                      ? 'border-amber-200 bg-amber-50 text-amber-800'
                      : 'border-blue-200 bg-blue-50 text-blue-700'
                  }`}
                >
                  {selectedFiles.length} / {maxImages} images selected
                </span>
              </div>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
                {selectedFiles.map((entry) => (
                  <div
                    key={entry.id}
                    className="group relative overflow-hidden rounded-lg border border-slate-200 bg-slate-50"
                  >
                    <div className="aspect-square w-full overflow-hidden bg-slate-200">
                      <img
                        src={entry.previewUrl}
                        alt={entry.file.name}
                        className="h-full w-full object-cover"
                      />
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        removeFile(entry.id);
                      }}
                      title="Remove image"
                      className="absolute right-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-slate-900/75 text-white opacity-90 transition-opacity hover:bg-rose-600"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                    <div className="p-2">
                      <p
                        className="truncate text-xs font-medium text-slate-800"
                        title={entry.file.name}
                      >
                        {entry.file.name}
                      </p>
                      <p className="font-mono text-[11px] text-slate-500">
                        {formatBytes(entry.file.size)}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Submit Bar */}
        <div className="flex flex-col items-stretch justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs sm:flex-row sm:items-center">
          <div className="text-xs text-slate-600">
            {!selectedModelLoaded ? (
              <span className="font-medium text-rose-700">
                Model file {activeTarget.modelFile} is not loaded on the backend.
              </span>
            ) : selectedFiles.length === 0 ? (
              `Select images above to inspect with ${activeTarget.modelFile} (${inspectionType}).`
            ) : (
              <span>
                Ready to inspect{' '}
                <strong className="text-slate-900">{selectedFiles.length}</strong>{' '}
                {selectedFiles.length === 1 ? 'image' : 'images'} for{' '}
                <strong className="text-slate-900">{inspectionType}</strong> using{' '}
                <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-slate-800">
                  {activeTarget.modelFile}
                </code>
                .
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={
              submitting ||
              selectedFiles.length === 0 ||
              !selectedModelLoaded ||
              overLimit
            }
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Inspecting... {uploadProgress > 0 ? `${uploadProgress}%` : ''}
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Run AI Inspection
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
