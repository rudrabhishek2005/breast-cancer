import React, { useState, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import { api } from '../api/client';
import { CorrelationHeatmap } from '../components/CorrelationHeatmap';
import { DataDriftView } from '../components/DataDriftView';
import {
  Database,
  BarChart2,
  Table as TableIcon,
  Upload,
  Info,
  CheckCircle2,
  AlertCircle,
  FileSpreadsheet,
  ShieldCheck
} from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';

export function DatasetExplorer() {
  const {
    currentEDA,
    loadingEDA,
    selectedDatasetId,
    setSelectedDatasetId,
    datasets,
    refreshDatasets,
    addToast
  } = useApp();

  const [activeTab, setActiveTab] = useState('summary'); // summary, correlations, preview, upload
  const [dlBenchmarks, setDlBenchmarks] = useState(null);
  const [uploadLoading, setUploadLoading] = useState(false);

  useEffect(() => {
    api.getDLBenchmarks()
      .then(data => setDlBenchmarks(data))
      .catch(() => {});
  }, []);
  const [uploadForm, setUploadForm] = useState({
    name: '',
    task_type: 'binary',
    target_col: '',
    description: '',
    file: null
  });

  const handleUploadSubmit = async (e) => {
    e.preventDefault();
    if (!uploadForm.file) {
      addToast('Please select a CSV file to upload', 'error');
      return;
    }
    if (!uploadForm.target_col) {
      addToast('Please enter the target column name', 'error');
      return;
    }

    const formData = new FormData();
    formData.append('file', uploadForm.file);
    formData.append('name', uploadForm.name || uploadForm.file.name.replace('.csv', ''));
    formData.append('task_type', uploadForm.task_type);
    formData.append('target_col', uploadForm.target_col);
    formData.append('description', uploadForm.description || '');

    setUploadLoading(true);
    try {
      const newDataset = await api.uploadDataset(formData);
      addToast(`Dataset "${newDataset.name}" uploaded successfully!`, 'success');
      await refreshDatasets();
      setSelectedDatasetId(newDataset.id);
      setActiveTab('summary');
    } catch (err) {
      addToast(err.message || 'Upload failed', 'error');
    } finally {
      setUploadLoading(false);
    }
  };

  if (loadingEDA) {
    return (
      <div className="p-12 text-center space-y-4">
        <div className="w-12 h-12 border-4 border-brand-500 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-sm font-medium text-slate-500">Generating automatic exploratory data analysis...</p>
      </div>
    );
  }

  if (!currentEDA) {
    return (
      <div className="p-12 text-center space-y-4">
        <AlertCircle className="w-12 h-12 text-amber-500 mx-auto" />
        <p className="text-sm font-medium text-slate-500">No EDA data found for this dataset.</p>
      </div>
    );
  }

  const {
    dataset_info,
    shape,
    memory_usage_kb,
    target_distribution,
    feature_statistics,
    correlation_matrix,
    preview_rows,
    columns
  } = currentEDA;

  // Prepare target distribution chart data
  const targetChartData = target_distribution?.type === 'categorical'
    ? Object.entries(target_distribution.counts || {}).map(([k, v]) => ({
        label: `Class ${k}`,
        count: v,
        pct: target_distribution.percentages?.[k] || 0
      }))
    : (target_distribution?.histogram || []).map(b => ({
        label: b.bin,
        count: b.count
      }));

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Top Header Card */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-black text-slate-900 dark:text-white">
              {dataset_info.name}
            </h1>
            <span className="text-xs font-mono font-bold uppercase px-2 py-0.5 rounded bg-green-100 text-green-800 dark:bg-green-950/60 dark:text-green-300">
              {dataset_info.task_type}
            </span>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {dataset_info.description || 'Automated Exploratory Data Analysis and Preprocessing Profile'}
          </p>
        </div>

        {/* Stats Pill Badges */}
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
            <span className="text-slate-400 block text-[10px] uppercase font-mono">Samples</span>
            <span className="font-bold text-slate-900 dark:text-white">{shape[0].toLocaleString()} specimens</span>
          </div>
          <div className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
            <span className="text-slate-400 block text-[10px] uppercase font-mono">Morphometry Features</span>
            <span className="font-bold text-slate-900 dark:text-white">{shape[1]} metrics</span>
          </div>
          <div className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
            <span className="text-slate-400 block text-[10px] uppercase font-mono">Memory</span>
            <span className="font-bold text-slate-900 dark:text-white">{memory_usage_kb} KB</span>
          </div>
          <div className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60">
            <span className="text-slate-400 block text-[10px] uppercase font-mono">Target</span>
            <span className="font-bold text-green-700 dark:text-green-400">{dataset_info.target_col}</span>
          </div>
        </div>
      </div>

      {/* Histopathology Slide Examination (If Breast Cancer) */}
      {dataset_info.id === 'breast_cancer' && (
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs pb-2 border-b border-slate-100 dark:border-slate-800">
            <div>
              <span className="font-bold text-slate-900 dark:text-white block">
                {dlBenchmarks?.dataset_info?.dataset_name || 'TCGA-BRCA Histopathology Biopsy Dataset'}
              </span>
              <span className="text-[11px] text-slate-500">
                {dlBenchmarks?.dataset_info?.source || 'NCI Genomic Data Commons (GDC) / TCIA'}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
              <span className="px-2 py-0.5 rounded bg-green-50 dark:bg-green-950/60 text-green-700 dark:text-green-300 font-bold">
                {(dlBenchmarks?.dataset_info?.total_images || 2800).toLocaleString()} Patches (224×224)
              </span>
              <span className="px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                Train: {(dlBenchmarks?.dataset_info?.train_samples || 2000).toLocaleString()} • Val: {dlBenchmarks?.dataset_info?.val_samples || 400} • Test: {dlBenchmarks?.dataset_info?.test_samples || 400}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="space-y-1.5 text-center">
              <div className="aspect-square rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-slate-100">
                <img src="/images/sample_benign_1.png" alt="Benign Biopsy" className="w-full h-full object-cover" />
              </div>
              <span className="text-[11px] font-bold text-emerald-600 block">Benign: Regular Chromatin</span>
            </div>
            <div className="space-y-1.5 text-center">
              <div className="aspect-square rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-slate-100">
                <img src="/images/sample_benign_3.png" alt="Benign Biopsy" className="w-full h-full object-cover" />
              </div>
              <span className="text-[11px] font-bold text-emerald-600 block">Benign: Smooth Contours</span>
            </div>
            <div className="space-y-1.5 text-center">
              <div className="aspect-square rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-slate-100">
                <img src="/images/sample_malignant_1.png" alt="Malignant Infiltrate" className="w-full h-full object-cover" />
              </div>
              <span className="text-[11px] font-bold text-rose-600 block">Malignant: Pleomorphism</span>
            </div>
            <div className="space-y-1.5 text-center">
              <div className="aspect-square rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-slate-100">
                <img src="/images/sample_malignant_3.png" alt="Malignant Infiltrate" className="w-full h-full object-cover" />
              </div>
              <span className="text-[11px] font-bold text-rose-600 block">Malignant: High Concavity</span>
            </div>
          </div>
        </div>
      )}

      {/* Tabs */}
      <div className="flex items-center gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
        <button
          onClick={() => setActiveTab('summary')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeTab === 'summary'
              ? 'bg-green-700 text-white shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          <BarChart2 className="w-4 h-4" />
          <span>Feature Stats & Target</span>
        </button>

        <button
          onClick={() => setActiveTab('correlations')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeTab === 'correlations'
              ? 'bg-green-700 text-white shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          <Info className="w-4 h-4" />
          <span>Correlation Heatmap</span>
        </button>

        <button
          onClick={() => setActiveTab('drift')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeTab === 'drift'
              ? 'bg-green-700 text-white shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <span>Data Drift & Stability</span>
        </button>

        <button
          onClick={() => setActiveTab('preview')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeTab === 'preview'
              ? 'bg-green-700 text-white shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          <TableIcon className="w-4 h-4" />
          <span>Data Preview</span>
        </button>

        <button
          onClick={() => setActiveTab('upload')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeTab === 'upload'
              ? 'bg-green-700 text-white shadow-sm'
              : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          <Upload className="w-4 h-4" />
          <span>Upload CSV</span>
        </button>
      </div>

      {/* Tab 1: Summary & Target Distribution */}
      {activeTab === 'summary' && (
        <div className="space-y-6">
          {/* Target Distribution Card */}
          <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Target Variable Distribution: <span className="text-brand-600 dark:text-brand-400">{dataset_info.target_col}</span>
              </h3>
              <span className="text-xs text-slate-400 font-mono">
                Task: {dataset_info.task_type}
              </span>
            </div>

            <div className="w-full h-48">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={targetChartData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
                  <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '0.75rem',
                      color: '#f8fafc',
                      fontSize: '11px'
                    }}
                  />
                  <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Feature Statistics Table */}
          <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Feature Schema & Descriptive Statistics
            </h3>
            <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50">
                    <th className="p-3 font-semibold text-slate-500">Feature</th>
                    <th className="p-3 font-semibold text-slate-500">Type</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Missing (%)</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Mean</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Std</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Min</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Median</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Max</th>
                    <th className="p-3 font-semibold text-slate-500 text-center">Unique</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono">
                  {feature_statistics.map(stat => (
                    <tr key={stat.column} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="p-3 font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                        {stat.column === dataset_info.target_col && (
                          <span className="w-2 h-2 rounded-full bg-brand-500" />
                        )}
                        <span>{stat.column}</span>
                      </td>
                      <td className="p-3 text-slate-500 text-[11px] font-sans">
                        {stat.data_type}
                      </td>
                      <td className="p-3 text-center">
                        <span className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                          stat.missing_pct > 0
                            ? 'bg-amber-100 dark:bg-amber-950/60 text-amber-700 dark:text-amber-400'
                            : 'text-slate-400'
                        }`}>
                          {stat.missing_pct}% ({stat.missing_count})
                        </span>
                      </td>
                      <td className="p-3 text-center text-slate-700 dark:text-slate-300">{stat.mean ?? '-'}</td>
                      <td className="p-3 text-center text-slate-700 dark:text-slate-300">{stat.std ?? '-'}</td>
                      <td className="p-3 text-center text-slate-700 dark:text-slate-300">{stat.min ?? '-'}</td>
                      <td className="p-3 text-center text-slate-700 dark:text-slate-300">{stat.median ?? '-'}</td>
                      <td className="p-3 text-center text-slate-700 dark:text-slate-300">{stat.max ?? '-'}</td>
                      <td className="p-3 text-center text-slate-500">{stat.unique_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Tab 2: Correlation Heatmap */}
      {activeTab === 'correlations' && (
        <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <CorrelationHeatmap matrix={correlation_matrix} />
        </div>
      )}

      {/* Tab 2.5: Data Drift Analysis */}
      {activeTab === 'drift' && (
        <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <DataDriftView datasetId={selectedDatasetId} />
        </div>
      )}

      {/* Tab 3: Data Preview */}
      {activeTab === 'preview' && (
        <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Sample Data Records (First 10 Rows)</h3>
            <span className="text-xs text-slate-400 font-mono">Columns: {columns.join(', ')}</span>
          </div>

          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl">
            <table className="w-full text-left border-collapse text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50">
                  {columns.map(c => (
                    <th key={c} className="p-3 font-semibold text-slate-600 dark:text-slate-300">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {preview_rows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    {columns.map(c => (
                      <td key={c} className="p-3 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                        {row[c] !== null && row[c] !== undefined ? String(row[c]) : <span className="text-slate-400 italic">null</span>}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Tab 4: Upload Custom CSV */}
      {activeTab === 'upload' && (
        <div className="max-w-2xl mx-auto p-8 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-6">
          <div className="space-y-1 text-center">
            <div className="w-12 h-12 rounded-2xl bg-brand-50 dark:bg-brand-950/50 border border-brand-200 dark:border-brand-900 flex items-center justify-center text-brand-600 dark:text-brand-400 mx-auto">
              <Upload className="w-6 h-6" />
            </div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white">Upload Your Own CSV Dataset</h2>
            <p className="text-xs text-slate-500">Provide tabular data with numerical and categorical features</p>
          </div>

          <form onSubmit={handleUploadSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                CSV File
              </label>
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setUploadForm({ ...uploadForm, file: e.target.files[0] })}
                required
                className="w-full text-xs text-slate-500 file:mr-4 file:py-2 file:px-4 file:rounded-xl file:border-0 file:text-xs file:font-semibold file:bg-brand-50 file:text-brand-700 dark:file:bg-brand-950/50 dark:file:text-brand-300 hover:file:bg-brand-100"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                Dataset Name
              </label>
              <input
                type="text"
                placeholder="e.g., Telco Customer Churn"
                value={uploadForm.name}
                onChange={(e) => setUploadForm({ ...uploadForm, name: e.target.value })}
                className="w-full px-3.5 py-2 text-xs rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-brand-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  Machine Learning Task
                </label>
                <select
                  value={uploadForm.task_type}
                  onChange={(e) => setUploadForm({ ...uploadForm, task_type: e.target.value })}
                  className="w-full px-3.5 py-2 text-xs rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-brand-500"
                >
                  <option value="binary">Binary Classification</option>
                  <option value="multiclass">Multiclass Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  Target Column Name
                </label>
                <input
                  type="text"
                  placeholder="e.g., Churn or price"
                  value={uploadForm.target_col}
                  onChange={(e) => setUploadForm({ ...uploadForm, target_col: e.target.value })}
                  required
                  className="w-full px-3.5 py-2 text-xs rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-brand-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                Description (Optional)
              </label>
              <textarea
                rows={2}
                placeholder="Brief description of the dataset and business context..."
                value={uploadForm.description}
                onChange={(e) => setUploadForm({ ...uploadForm, description: e.target.value })}
                className="w-full px-3.5 py-2 text-xs rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-brand-500"
              />
            </div>

            <button
              type="submit"
              disabled={uploadLoading}
              className="w-full py-3 rounded-xl bg-green-700 hover:bg-green-800 text-white font-bold text-xs shadow-md transition-all flex items-center justify-center gap-2"
            >
              {uploadLoading ? (
                <>
                  <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  <span>Processing CSV & Generating EDA...</span>
                </>
              ) : (
                <>
                  <Upload className="w-4 h-4" />
                  <span>Upload & Launch EDA</span>
                </>
              )}
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
