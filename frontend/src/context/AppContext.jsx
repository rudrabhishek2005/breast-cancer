import React, { createContext, useContext, useState, useEffect } from 'react';
import { api } from '../api/client';

const AppContext = createContext(null);

export function AppProvider({ children }) {
  // Theme state: default to professional clinical dark slate & crimson
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem('hyperbench_theme_v2');
    if (!saved) {
      localStorage.setItem('hyperbench_theme_v2', 'dark');
      return 'dark';
    }
    return saved;
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    localStorage.setItem('hyperbench_theme_v2', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme(prev => (prev === 'dark' ? 'light' : 'dark'));
  };

  // Navigation state with URL Hash synchronization
  const VALID_PAGES = ['landing', 'eda', 'training', 'comparison', 'model_detail', 'predict', 'methodology', 'report'];
  
  const getPageFromHash = () => {
    if (typeof window === 'undefined') return 'landing';
    const hash = window.location.hash.replace(/^#\/?/, '').toLowerCase().trim();
    return VALID_PAGES.includes(hash) ? hash : 'landing';
  };

  const [activePage, setActivePageRaw] = useState(() => getPageFromHash());

  const setActivePage = (page) => {
    if (VALID_PAGES.includes(page)) {
      if (typeof window !== 'undefined') {
        window.location.hash = page;
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
      setActivePageRaw(page);
    }
  };

  useEffect(() => {
    const handleHashChange = () => {
      const page = getPageFromHash();
      setActivePageRaw(page);
    };
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, []);
  const [selectedModelRunId, setSelectedModelRunId] = useState(null);

  // Datasets state
  const [datasets, setDatasets] = useState([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState('breast_cancer');
  const [currentEDA, setCurrentEDA] = useState(null);
  const [loadingEDA, setLoadingEDA] = useState(false);

  // Experiments state
  const [experiments, setExperiments] = useState([]);
  const [activeExperimentId, setActiveExperimentId] = useState(null);

  // Toasts
  const [toasts, setToasts] = useState([]);

  const addToast = (message, type = 'info') => {
    const id = Date.now();
    setToasts(prev => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts(prev => prev.filter(t => t.id !== id));
    }, 4500);
  };

  // Load initial datasets
  const refreshDatasets = async () => {
    try {
      const data = await api.getDatasets();
      setDatasets(data);
      if (data.length > 0 && !selectedDatasetId) {
        setSelectedDatasetId(data[0].id);
      }
    } catch (err) {
      console.error('Failed to load datasets:', err);
    }
  };

  // Load all experiments and sync active experiment with selected dataset
  const refreshExperiments = async () => {
    try {
      const exps = await api.getExperiments();
      setExperiments(exps);
      // Auto-select latest completed experiment matching current dataset
      const matching = exps.find(e => e.dataset_id === selectedDatasetId && e.status === 'completed');
      if (matching) {
        setActiveExperimentId(matching.id);
      } else if (exps.length > 0 && !activeExperimentId) {
        setActiveExperimentId(exps[0].id);
      }
    } catch (err) {
      console.error('Failed to load experiments:', err);
    }
  };

  // Load EDA when selected dataset changes
  useEffect(() => {
    refreshDatasets();
  }, []);

  useEffect(() => {
    refreshExperiments();
  }, [selectedDatasetId]);

  useEffect(() => {
    if (!selectedDatasetId) return;

    let isMounted = true;
    setLoadingEDA(true);
    api.getDatasetEDA(selectedDatasetId)
      .then(edaData => {
        if (isMounted) {
          setCurrentEDA(edaData);
          setLoadingEDA(false);
        }
      })
      .catch(err => {
        if (isMounted) {
          console.error('EDA fetch error:', err);
          setLoadingEDA(false);
        }
      });

    return () => { isMounted = false; };
  }, [selectedDatasetId]);

  const value = {
    theme,
    toggleTheme,
    activePage,
    setActivePage,
    selectedModelRunId,
    setSelectedModelRunId,
    datasets,
    refreshDatasets,
    selectedDatasetId,
    setSelectedDatasetId,
    currentEDA,
    loadingEDA,
    experiments,
    refreshExperiments,
    activeExperimentId,
    setActiveExperimentId,
    toasts,
    addToast
  };

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
}
