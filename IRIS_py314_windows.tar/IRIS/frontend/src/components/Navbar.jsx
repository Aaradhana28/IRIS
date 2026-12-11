import { NavLink } from "react-router-dom";
import { Moon, Sun, Satellite } from "lucide-react";
import { useTheme } from "../context/ThemeContext";

const LINKS = [
  { to: "/", label: "Dashboard" },
  { to: "/process", label: "Process" },
  { to: "/results", label: "Results" },
  { to: "/analytics", label: "Analytics" },
  { to: "/settings", label: "Settings" },
  { to: "/about", label: "About" },
];

export default function Navbar() {
  const { dark, toggle } = useTheme();

  return (
    <header className="sticky top-0 z-50 glass shadow-glass">
      <div className="mx-auto max-w-7xl px-6 h-16 flex items-center justify-between">
        <NavLink to="/" className="flex items-center gap-2 font-display font-semibold text-lg">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-spectrum-gradient text-white">
            <Satellite size={16} strokeWidth={2.4} />
          </span>
          <span>
            IRIS
          </span>
        </NavLink>

        <nav className="hidden md:flex items-center gap-1">
          {LINKS.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              className={({ isActive }) =>
                `relative px-3 py-2 text-sm font-medium rounded-lg transition-colors ${
                  isActive
                    ? "text-spectrum-blue"
                    : "text-ink-500 hover:text-ink-900 dark:hover:text-white"
                }`
              }
            >
              {({ isActive }) => (
                <>
                  {l.label}
                  {isActive && (
                    <span className="absolute left-3 right-3 -bottom-[1px] h-[2px] bg-spectrum-gradient rounded-full" />
                  )}
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <button
          onClick={toggle}
          aria-label="Toggle dark mode"
          className="grid h-9 w-9 place-items-center rounded-full hover:bg-ink-900/5 dark:hover:bg-white/10 transition-colors"
        >
          {dark ? <Sun size={18} /> : <Moon size={18} />}
        </button>
      </div>

      <nav className="md:hidden flex overflow-x-auto gap-1 px-4 pb-2">
        {LINKS.map((l) => (
          <NavLink
            key={l.to}
            to={l.to}
            className={({ isActive }) =>
              `whitespace-nowrap px-3 py-1.5 text-xs font-medium rounded-full ${
                isActive ? "bg-spectrum-gradient text-white" : "text-ink-500 bg-ink-900/5 dark:bg-white/10"
              }`
            }
          >
            {l.label}
          </NavLink>
        ))}
      </nav>
    </header>
  );
}
