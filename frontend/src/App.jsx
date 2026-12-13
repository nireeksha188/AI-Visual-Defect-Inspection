import { useCallback, useEffect, useState } from 'react';
import {
  BarChart3,
  CheckSquare,
  History,
  LayoutDashboard,
  Menu,
  PlusCircle,
  RefreshCw,
  ScanEye,
  X,
} from 'lucide-react';
import { inspectionApi } from './api/client';
import AnalyticsView from './components/AnalyticsView';
import DashboardView from './components/DashboardView';
import InspectionHistoryView from './components/InspectionHistoryView';
import InspectionResultsView from './components/InspectionResultsView';
import NewInspectionView from './components/NewInspectionView';
import { ModelModeBadge } from './components/StatusBadge';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'new', label: 'New Inspection', icon: PlusCircle },
  { id: 'results', label: 'Inspection Results', icon: CheckSquare },
  { id: 'history', label: 'Inspection History', icon: History },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
];

const PAGE_META = {
  dashboard: {
    title: 'Quality Control Dashboard',
    subtitle: 'Overview of fastener inspection throughput and defect rates',
  },
  new: {
    title: 'New Fastener Inspection',
    subtitle: 'Upload single or multiple images to run AI OK/NG classification',
  },
  results: {
    title: 'Inspection Results',
    subtitle: 'Detailed per-image OK/NG predictions and batch quality summary',
  },
  history: {
    title: 'Inspection History',
    subtitle: 'Browse and inspect all batches persisted in SQLite',
  },
  analytics: {
    title: 'Inspection Analytics',
    subtitle: 'OK vs NG distribution, batch trends, and confidence breakdown',
  },
};

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [dashboard, setDashboard] = useState(null);
  const [dashboardLoading, setDashboardLoading] = useState(true);
  const [dashboardError, setDashboardError] = useState('');

  const [activeBatch, setActiveBatch] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);

  const [reloadingModel, setReloadingModel] = useState(false);

  const fetchDashboard = useCallback(async () => {
    setDashboardLoading(true);
    setDashboardError('');
    try {
      const data = await inspectionApi.getDashboard();
      setDashboard(data);
    } catch (err) {
      setDashboardError(
        err?.response?.data?.detail ||
          'Cannot reach backend API. Start FastAPI on port 8000.'
      );
    } finally {
      setDashboardLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    inspectionApi
      .getDashboard()
      .then((data) => {
        if (!cancelled) {
          setDashboard(data);
          setDashboardError('');
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setDashboardError(
            err?.response?.data?.detail ||
              'Cannot reach backend API. Start FastAPI on port 8000.'
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setDashboardLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleNavigate = (tabId) => {
    setActiveTab(tabId);
    setMobileMenuOpen(false);
    if (tabId === 'dashboard') {
      fetchDashboard();
    }
  };

  const handleViewBatch = async (batchId) => {
    setActiveTab('results');
    setMobileMenuOpen(false);
    setBatchLoading(true);
    try {
      const detail = await inspectionApi.getInspectionDetail(batchId);
      setActiveBatch(detail);
    } catch {
      setActiveBatch(null);
    } finally {
      setBatchLoading(false);
    }
  };

  const handleInspectionComplete = (newBatch) => {
    setActiveBatch(newBatch);
    setActiveTab('results');
    fetchDashboard();
  };

  const handleBatchDeleted = (deletedId) => {
    if (activeBatch?.id === deletedId) {
      setActiveBatch(null);
    }
    fetchDashboard();
  };

  const handleReloadModel = async () => {
    setReloadingModel(true);
    try {
      await inspectionApi.reloadModel();
      await fetchDashboard();
    } finally {
      setReloadingModel(false);
    }
  };

  const currentMeta = PAGE_META[activeTab] || PAGE_META.dashboard;
  const modelStatus = dashboard?.model_status;

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          onClick={() => setMobileMenuOpen(false)}
          className="fixed inset-0 z-30 bg-slate-950/50 lg:hidden"
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col bg-slate-900 text-slate-100 transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-800 px-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 text-white">
              <ScanEye className="h-5 w-5" />
            </div>
            <div>
              <p className="text-sm font-bold tracking-tight text-white">
                VisionQC
              </p>
              <p className="text-[11px] text-slate-400">Fastener Inspection</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-md p-1 text-slate-400 hover:text-white lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavigate(item.id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                  active
                    ? 'bg-blue-600 text-white shadow-xs'
                    : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800 p-4 text-xs">
          <p className="font-semibold uppercase tracking-wider text-slate-400">
            Model Pipeline
          </p>
          <p className="mt-1 text-slate-300">
            PyTorch ResNet-18 · OpenCV
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-400">
            {modelStatus?.loaded
              ? `Body + Head ready (${modelStatus.device})`
              : 'Checking model weights...'}
          </p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-slate-200 bg-white/95 px-4 backdrop-blur-xs sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-base font-bold text-slate-900 sm:text-lg">
                {currentMeta.title}
              </h1>
              <p className="hidden text-xs text-slate-500 sm:block">
                {currentMeta.subtitle}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {modelStatus && <ModelModeBadge mode={modelStatus.mode} compact />}
            <button
              type="button"
              onClick={fetchDashboard}
              title="Refresh data"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${dashboardLoading ? 'animate-spin' : ''}`}
              />
              <span className="hidden sm:inline">Refresh</span>
            </button>
          </div>
        </header>

        {/* Page Viewport */}
        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          {activeTab === 'dashboard' && (
            <DashboardView
              dashboard={dashboard}
              loading={dashboardLoading}
              error={dashboardError}
              onNavigate={handleNavigate}
              onViewBatch={handleViewBatch}
              onReloadModel={handleReloadModel}
              reloadingModel={reloadingModel}
            />
          )}

          {activeTab === 'new' && (
            <NewInspectionView
              modelStatus={modelStatus}
              onInspectionComplete={handleInspectionComplete}
            />
          )}

          {activeTab === 'results' && (
            <InspectionResultsView
              batch={activeBatch}
              loading={batchLoading}
              onNavigate={handleNavigate}
              onBackToHistory={() => handleNavigate('history')}
            />
          )}

          {activeTab === 'history' && (
            <InspectionHistoryView
              onViewBatch={handleViewBatch}
              onNavigate={handleNavigate}
              onBatchDeleted={handleBatchDeleted}
            />
          )}

          {activeTab === 'analytics' && (
            <AnalyticsView onNavigate={handleNavigate} />
          )}
        </main>
      </div>
    </div>
  );
}
