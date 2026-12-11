import { BrowserRouter, Routes, Route } from "react-router-dom";
import { ThemeProvider } from "./context/ThemeContext";
import { JobProvider } from "./context/JobContext";
import Navbar from "./components/Navbar";
import Dashboard from "./pages/Dashboard";
import Process from "./pages/Process";
import Results from "./pages/Results";
import Analytics from "./pages/Analytics";
import Settings from "./pages/Settings";
import About from "./pages/About";

export default function App() {
  return (
    <ThemeProvider>
      <JobProvider>
        <BrowserRouter>
          <div className="min-h-screen bg-surface-soft dark:bg-spectrum-ir text-ink-900 dark:text-white transition-colors">
            <Navbar />
            <main>
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/process" element={<Process />} />
                <Route path="/results" element={<Results />} />
                <Route path="/analytics" element={<Analytics />} />
                <Route path="/settings" element={<Settings />} />
                <Route path="/about" element={<About />} />
              </Routes>
            </main>
          </div>
        </BrowserRouter>
      </JobProvider>
    </ThemeProvider>
  );
}
