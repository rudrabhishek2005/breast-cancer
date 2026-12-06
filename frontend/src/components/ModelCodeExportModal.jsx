import React, { useState, useEffect } from 'react';
import { api } from '../api/client';
import { Terminal, Copy, Check, Code, X } from 'lucide-react';

export function ModelCodeExportModal({ modelRunId, onClose, addToast }) {
  const [codeData, setCodeData] = useState(null);
  const [activeTab, setActiveTab] = useState('curl'); // curl, python_api, python_standalone
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!modelRunId) return;
    api.getModelCodeExport(modelRunId)
      .then(res => setCodeData(res))
      .catch(console.error);
  }, [modelRunId]);

  if (!codeData) return null;

  const currentCode = codeData[activeTab] || '';

  const handleCopy = () => {
    navigator.clipboard.writeText(currentCode);
    setCopied(true);
    addToast('Code snippet copied to clipboard!', 'success');
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/70 backdrop-blur-sm animate-in fade-in">
      <div className="w-full max-w-2xl rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden space-y-4 p-6">
        {/* Modal Header */}
        <div className="flex items-center justify-between pb-3 border-b border-slate-100 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <div className="p-2 rounded-xl bg-green-50 dark:bg-green-950/50 text-green-600 border border-green-200 dark:border-green-900">
              <Code className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-slate-900 dark:text-white">
                Production Deployment Code Generator
              </h3>
              <p className="text-xs text-slate-500">
                Ready-to-use snippets for serving {codeData.model_name}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Tab switchers */}
        <div className="flex items-center justify-between">
          <div className="flex gap-2">
            <button
              onClick={() => setActiveTab('curl')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                activeTab === 'curl'
                  ? 'bg-green-700 text-white'
                  : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-200'
              }`}
            >
              cURL (HTTP)
            </button>
            <button
              onClick={() => setActiveTab('python_api')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                activeTab === 'python_api'
                  ? 'bg-green-700 text-white'
                  : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-200'
              }`}
            >
              Python (Requests API)
            </button>
            <button
              onClick={() => setActiveTab('python_standalone')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                activeTab === 'python_standalone'
                  ? 'bg-green-700 text-white'
                  : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400 hover:bg-slate-200'
              }`}
            >
              Standalone Local (.joblib)
            </button>
          </div>

          <button
            onClick={handleCopy}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 transition-colors"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5 text-slate-400" />}
            <span>{copied ? 'Copied!' : 'Copy Code'}</span>
          </button>
        </div>

        {/* Code display block */}
        <pre className="p-4 rounded-xl bg-slate-950 text-green-200 font-mono text-xs overflow-x-auto border border-slate-800 leading-relaxed max-h-80">
          {currentCode}
        </pre>

        <div className="pt-2 text-right">
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 text-xs font-semibold text-slate-700 dark:text-slate-200"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
