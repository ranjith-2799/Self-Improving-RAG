# ============================================================================
#  FRONTEND DEPENDENCIES  —  Self-Improving RAG Pipeline  (React 18 + Vite)
# ----------------------------------------------------------------------------
#  NOTE: The frontend uses Node.js / npm, NOT Python. This file is only a
#  human-readable REFERENCE of the packages we will install. The REAL source
#  of truth is package.json (auto-created by Vite). You do NOT run
#  `pip install` here — you run the `npm install` commands shown below.
#
#  Step 1 — scaffold the app (creates package.json, run once):
#      npm create vite@latest frontend -- --template react-ts
#
#  Step 2 — install the packages below with npm.
# ============================================================================

# ---- Core framework (created by the Vite scaffold above) -------------------
react                       # UI library (React 18)
react-dom                   # Renders React components into the browser DOM
vite                        # Build tool + fast dev server (HMR)
typescript                  # Typed JavaScript

#   npm install these:
# ---- Routing ---------------------------------------------------------------
react-router-dom            # Client-side routes: upload / chat / dashboard pages

# ---- Server state / data fetching ------------------------------------------
@tanstack/react-query       # Caching, refetching, loading & error states for API calls
axios                       # HTTP client for calling the FastAPI backend

# ---- Styling ---------------------------------------------------------------
tailwindcss                 # Utility-first CSS framework (with dark mode)
postcss                     # Required by Tailwind
autoprefixer                # Adds vendor prefixes to CSS automatically

# ---- UI components ----------------------------------------------------------
# shadcn/ui                 # Added later via `npx shadcn@latest init` (not npm install)
#                           # Built on Radix primitives, themed with Tailwind

# ---- Charts (Phase 7 dashboard) --------------------------------------------
recharts                    # Line charts for eval metrics + A/B comparison views

# ---- Dev tooling ------------------------------------------------------------
eslint                      # Linter — catches code issues (runs in CI)
prettier                    # Code formatter
vitest                      # Component/unit test runner

# ============================================================================
#  Quick install (after scaffolding) — copy/paste:
#
#    cd frontend
#    npm install
#    npm install react-router-dom @tanstack/react-query axios recharts
#    npm install -D tailwindcss postcss autoprefixer eslint prettier vitest
# ============================================================================
