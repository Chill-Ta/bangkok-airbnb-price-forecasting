"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Cpu,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import BatchCsvTab from "@/components/BatchCsvTab";
import ModelInsightsTab from "@/components/ModelInsightsTab";
import SingleEstimatorTab from "@/components/SingleEstimatorTab";
import { API_BASE_URL, fetchMetadata } from "@/lib/apiClient";
import type { ModelMetadata } from "@/lib/types";

type TabId = "single" | "batch" | "insights";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("single");
  const [meta, setMeta] = useState<ModelMetadata | null>(null);
  const [engineStatus, setEngineStatus] = useState<"loading" | "ready" | "error">(
    "loading"
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const initEngine = useCallback(async () => {
    setEngineStatus("loading");
    setErrorMsg(null);
    try {
      const data = await fetchMetadata();
      setMeta(data);
      setEngineStatus("ready");
    } catch (err) {
      setEngineStatus("error");
      setErrorMsg(
        err instanceof Error
          ? err.message
          : `Could not reach FastAPI backend at ${API_BASE_URL}.`
      );
    }
  }, []);

  useEffect(() => {
    void initEngine();
  }, [initEngine]);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Glassmorphic Sticky Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-md">
        <div className="mx-auto max-w-6xl px-4 py-4 sm:px-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3">
              <div className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-rose-500 to-rose-600 text-base font-extrabold text-white shadow-md shadow-rose-500/20">
                ฿
                <span className="absolute -bottom-0.5 -right-0.5 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-white shadow-sm">
                  <Sparkles className="h-2.5 w-2.5 text-rose-600" />
                </span>
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-lg font-bold tracking-tight text-slate-900 sm:text-xl">
                    Bangkok Airbnb Price Forecasting &amp; Valuation Engine
                  </h1>
                  <span className="hidden rounded-full bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-600 sm:inline-block">
                    v{meta?.version ?? "2.0"}
                  </span>
                </div>
                <p className="text-xs text-slate-500">
                  Dual-Model LightGBM (CQR Cold-Start Valuation + Rolling-Origin Forecast) • Next.js + FastAPI
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {engineStatus === "loading" && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200/80">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Connecting to FastAPI...
                </span>
              )}
              {engineStatus === "ready" && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1.5 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200/80">
                  <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                  <Cpu className="h-3.5 w-3.5" />
                  FastAPI Connected
                </span>
              )}
              {engineStatus === "error" && (
                <button
                  type="button"
                  onClick={() => void initEngine()}
                  className="inline-flex items-center gap-1.5 rounded-full bg-red-50 px-3 py-1.5 text-xs font-medium text-red-700 ring-1 ring-red-200 transition hover:bg-red-100"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Reconnect API
                </button>
              )}
            </div>
          </div>

          {/* Segmented Navigation Bar */}
          <nav className="mt-4 inline-flex w-full gap-1 overflow-x-auto rounded-2xl bg-slate-100/90 p-1 sm:w-auto">
            {(
              [
                {
                  id: "single",
                  label: "Single-Listing Estimator",
                  icon: SlidersHorizontal,
                },
                {
                  id: "batch",
                  label: "Batch CSV Predictor",
                  icon: FileSpreadsheet,
                },
                {
                  id: "insights",
                  label: "Benchmarks & Insights",
                  icon: BarChart3,
                },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`inline-flex flex-1 shrink-0 items-center justify-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold transition-all sm:flex-initial sm:text-sm ${
                  activeTab === id
                    ? "bg-white text-slate-900 shadow-sm ring-1 ring-slate-200/80"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${
                    activeTab === id ? "text-rose-600" : "text-slate-400"
                  }`}
                />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-8">
        {engineStatus === "error" && (
          <div className="flex flex-col items-start justify-between gap-4 rounded-2xl border border-red-200 bg-red-50/90 p-5 text-sm text-red-800 sm:flex-row sm:items-center">
            <div>
              <div className="font-semibold">
                Cannot connect to FastAPI Backend ({API_BASE_URL})
              </div>
              <p className="mt-0.5 text-xs text-red-700">
                {errorMsg} — Start the backend with{" "}
                <code className="rounded bg-red-100 px-1.5 py-0.5 font-mono">
                  uvicorn api:app --reload --port 8000
                </code>{" "}
                inside <code className="rounded bg-red-100 px-1 py-0.5 font-mono">ml/</code>.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void initEngine()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-red-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-red-700"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Try Again
            </button>
          </div>
        )}

        {engineStatus === "loading" && !meta && (
          <div className="flex flex-col items-center justify-center rounded-3xl border border-slate-200/80 bg-white/90 py-24 shadow-sm">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-rose-50 ring-1 ring-rose-100">
              <Loader2 className="h-7 w-7 animate-spin text-rose-600" />
            </div>
            <p className="mt-4 text-sm font-semibold text-slate-800">
              Connecting to FastAPI Pricing Engine...
            </p>
            <p className="mt-1 font-mono text-xs text-slate-500">{API_BASE_URL}</p>
          </div>
        )}

        {meta && (
          <>
            {activeTab === "single" && <SingleEstimatorTab meta={meta} />}
            {activeTab === "batch" && <BatchCsvTab />}
            {activeTab === "insights" && <ModelInsightsTab meta={meta} />}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="mt-12 border-t border-slate-200/80 bg-white/70 py-5">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-2 px-4 text-xs text-slate-500 sm:flex-row sm:px-6">
          <div className="flex items-center gap-1.5">
            <ShieldCheck className="h-4 w-4 text-emerald-600" />
            <span>Zero-leakage GroupSplit + Rolling-Origin ML Pipeline</span>
          </div>
          <div>
            Next.js 16 • FastAPI • LightGBM
          </div>
        </div>
      </footer>
    </div>
  );
}
