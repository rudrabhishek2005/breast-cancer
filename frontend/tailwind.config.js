/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        // Clinical Oncology Dark Multi-Layered Scale
        slate: {
          50: '#f8fafc',
          100: '#f1f5f9',
          200: '#e2e8f0',
          300: '#cbd5e1',
          400: '#94a3b8',
          500: '#64748b',
          600: '#475569',
          700: '#233048', // Fine separator / border
          800: '#182235', // Sculpted "light-dark" well & stats tile
          850: '#151d2c', // Subcard elevate
          900: '#121826', // Primary dark card surface
          950: '#090d16', // Deep obsidian canvas
        },
        // Clinical Green & White Oncology Palette (No AI neon colors)
        brand: {
          50: '#f0fdf4',
          100: '#dcfce7',
          200: '#bbf7d0',
          300: '#86efac',
          400: '#4ade80',
          500: '#22c55e', // Clinical green
          600: '#16a34a', // Clinical oncology primary
          700: '#15803d', // Deep surgical green
          800: '#166534', // Authoritative forest green
          900: '#14532d', // Deep emerald
          950: '#052e16',
        },
        clinical: {
          green: '#16a34a',
          emerald: '#059669',
          forest: '#15803d',
          rose: '#f43f5e',
          slate: '#1e293b',
          alert: '#dc2626',
          success: '#16a34a',
        },
        surface: {
          base: '#090d16',       // Deepest canvas background
          nav: '#0d131f',        // Sidebar and top navigation
          card: '#121826',       // Primary card containers
          cardHover: '#161f31',  // Elevated card hover
          well: '#182235',       // Light dark inner wells and stat boxes
          wellBorder: '#233048', // Subtle borders for wells
          border: '#1e293b',     // Card outer borders
          highlight: '#2d3b55',  // Focus rings and active item borders
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'SFMono-Regular', 'Menlo', 'monospace']
      }
    },
  },
  plugins: [],
}
