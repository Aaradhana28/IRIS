/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        spectrum: {
          ir: "#141832",
          deep: "#16264D",
          blue: "#2F6FED",
          sky: "#6FA8FF",
          amber: "#FF7A45",
        },
        ink: {
          900: "#0B1220",
          700: "#33394A",
          500: "#6B7280",
          300: "#C7CCD6",
        },
        surface: {
          DEFAULT: "#FFFFFF",
          soft: "#F6F8FC",
        },
      },
      fontFamily: {
        display: ["'Space Grotesk'", "sans-serif"],
        body: ["'Inter'", "sans-serif"],
        mono: ["'JetBrains Mono'", "monospace"],
      },
      backgroundImage: {
        "spectrum-gradient": "linear-gradient(90deg, #141832 0%, #2F6FED 50%, #FF7A45 100%)",
        "spectrum-gradient-soft": "linear-gradient(135deg, rgba(20,24,50,0.06) 0%, rgba(47,111,237,0.10) 50%, rgba(255,122,69,0.10) 100%)",
      },
      boxShadow: {
        glass: "0 8px 32px rgba(20,38,77,0.08)",
        "glass-lg": "0 16px 48px rgba(20,38,77,0.14)",
      },
      borderRadius: {
        xl2: "1.25rem",
      },
    },
  },
  plugins: [],
};
