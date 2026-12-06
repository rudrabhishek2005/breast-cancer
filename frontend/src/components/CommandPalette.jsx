import React, { useState, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import {
  Search,
  LayoutDashboard,
  BarChart3,
  Sliders,
  Scale,
  BrainCircuit,
  Binary,
  BookOpen,
  FileDown,
  Database,
  Sun,
  Moon,
  X
} from 'lucide-react';

export function CommandPalette({ isOpen, onClose }) {
  const {
    setActivePage,
    datasets,
    setSelectedDatasetId,
    toggleTheme,
    theme
  } = useApp();

  const [search, setSearch] = useState('');

  // Handle ESC key
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    if (isOpen) {
      window.addEventListener('keydown', handleKeyDown);
    }
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const actions = [
    { label: 'Go to Overview Dashboard', icon: LayoutDashboard, action: () => { setActivePage('landing'); onClose(); } },
    { label: 'Explore Dataset & EDA', icon: BarChart3, action: () => { setActivePage('eda'); onClose(); } },
    { label: 'Launch Model Benchmark', icon: Sliders, action: () => { setActivePage('training'); onClose(); } },
    { label: 'View Model Leaderboard', icon: Scale, action: () => { setActivePage('comparison'); onClose(); } },
    { label: 'Interactive Predict Studio', icon: Binary, action: () => { setActivePage('predict'); onClose(); } },
    { label: 'SHAP & Model Deep Dive', icon: BrainCircuit, action: () => { setActivePage('model_detail'); onClose(); } },
    { label: 'AutoML Methodology', icon: BookOpen, action: () => { setActivePage('methodology'); onClose(); } },
    { label: 'Export Executive Report', icon: FileDown, action: () => { setActivePage('report'); onClose(); } },
    { label: `Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Mode`, icon: theme === 'dark' ? Sun : Moon, action: () => { toggleTheme(); onClose(); } },
  ];

  // Also add datasets
  datasets.forEach(d => {
    actions.push({
      label: `Switch Dataset: ${d.name} (${d.task_type})`,
      icon: Database,
      action: () => {
        setSelectedDatasetId(d.id);
        onClose();
      }
    });
  });

  const filtered = actions.filter(a => a.label.toLowerCase().includes(search.toLowerCase()));

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center pt-24 p-4 bg-slate-950/70 backdrop-blur-sm animate-in fade-in">
      <div className="w-full max-w-lg rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden space-y-2 p-3">
        <div className="flex items-center gap-2.5 px-3 py-2 border-b border-slate-100 dark:border-slate-800">
          <Search className="w-4 h-4 text-slate-400" />
          <input
            type="text"
            autoFocus
            placeholder="Type a command or search (e.g. Breast Cancer, Predict, Train)..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full text-xs bg-transparent text-slate-900 dark:text-white placeholder-slate-400 focus:outline-none"
          />
          <kbd className="text-[10px] font-mono text-slate-400 px-1.5 py-0.5 rounded border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800">
            ESC
          </kbd>
        </div>

        <div className="max-h-72 overflow-y-auto space-y-1 p-1">
          {filtered.length === 0 ? (
            <div className="p-6 text-center text-xs text-slate-400">No matching commands.</div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              return (
                <button
                  key={idx}
                  onClick={item.action}
                  className="w-full text-left px-3 py-2 rounded-xl text-xs flex items-center gap-3 hover:bg-brand-50 dark:hover:bg-brand-950/50 hover:text-brand-600 dark:hover:text-brand-300 text-slate-700 dark:text-slate-300 transition-colors"
                >
                  <Icon className="w-4 h-4 text-slate-400 shrink-0" />
                  <span className="font-medium truncate">{item.label}</span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
