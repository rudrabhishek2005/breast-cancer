import React, { useState, useEffect } from 'react';
import { useApp } from './context/AppContext';
import { Navbar } from './components/Navbar';
import { Sidebar } from './components/Sidebar';
import { ToastContainer } from './components/Toast';
import { CommandPalette } from './components/CommandPalette';

import { LandingPage } from './pages/LandingPage';
import { DatasetExplorer } from './pages/DatasetExplorer';
import { TrainingPage } from './pages/TrainingPage';
import { ComparisonDashboard } from './pages/ComparisonDashboard';
import { ModelDetailPage } from './pages/ModelDetailPage';
import { PredictPage } from './pages/PredictPage';
import { MethodologyPage } from './pages/MethodologyPage';
import { ExportReportPage } from './pages/ExportReportPage';

export function App() {
  const { activePage } = useApp();
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault();
        setCommandPaletteOpen(prev => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const renderActivePage = () => {
    switch (activePage) {
      case 'landing':
        return <LandingPage />;
      case 'eda':
        return <DatasetExplorer />;
      case 'training':
        return <TrainingPage />;
      case 'comparison':
        return <ComparisonDashboard />;
      case 'model_detail':
        return <ModelDetailPage />;
      case 'predict':
        return <PredictPage />;
      case 'methodology':
        return <MethodologyPage />;
      case 'report':
        return <ExportReportPage />;
      default:
        return <LandingPage />;
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-[#090d16] text-slate-900 dark:text-slate-100 flex flex-col font-sans transition-colors duration-200">
      <Navbar onOpenCommandPalette={() => setCommandPaletteOpen(true)} />

      <div className="flex-1 flex max-w-7xl w-full mx-auto">
        <Sidebar />
        <main className="flex-1 p-4 sm:p-6 lg:p-8 overflow-y-auto">
          {renderActivePage()}
        </main>
      </div>

      <CommandPalette
        isOpen={commandPaletteOpen}
        onClose={() => setCommandPaletteOpen(false)}
      />

      <ToastContainer />
    </div>
  );
}
export default App;
