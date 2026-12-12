"use client";

import React, { useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Loader2,
  Search,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  fetchSampleCsvFile,
  getSampleDownloadUrl,
  predictCsvFileApi,
} from "@/lib/apiClient";
import type {
  BatchValidationReport,
  PredictionRowResult,
} from "@/lib/types";

function formatThb(val: number): string {
  return `฿${Math.round(val).toLocaleString("en-US")}`;
}

function isEmptyPriceCell(val: unknown): boolean {
  if (val === undefined || val === null) return true;
  const s = String(val).trim().toLowerCase();
  return s === "" || s === "nan" || s === "null" || s === "na" || s === "none";
}

export default function BatchCsvTab() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const [results, setResults] = useState<PredictionRowResult[]>([]);
  const [report, setReport] = useState<BatchValidationReport | null>(null);
  const [modeFilter, setModeFilter] = useState<"ALL" | "Forecast" | "Cold-Start">("ALL");
  const [searchQuery, setSearchQuery] = useState("");

  async function processCsvFile(file: File) {
    setError(null);
    setFileName(file.name);
    setIsRunning(true);
    setProgress(25);

    try {
      const { predictions, report: valReport } = await predictCsvFileApi(file);
      setProgress(100);
      setResults(predictions);
      setReport(valReport);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run prediction.");
      setResults([]);
      setReport(null);
    } finally {
      setIsRunning(false);
    }
  }

  function handleFile(file: File) {
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please upload a valid .csv file.");
      return;
    }
    void processCsvFile(file);
  }

  async function loadSampleCsv(sampleName: string) {
    setError(null);
    setIsRunning(true);
    setProgress(15);
    try {
      const file = await fetchSampleCsvFile(sampleName);
      await processCsvFile(file);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load sample CSV.");
      setIsRunning(false);
    }
  }

  function handleDownloadCsv() {
    if (results.length === 0) return;
    const exportRows = results.map((r) => {
      const out: Record<string, string | number> = { ...r.rawRow };
      if ("price" in out && isEmptyPriceCell(out.price)) {
        out.price = r.predicted_price;
      }
      out.predicted_price_thb = r.predicted_price;
      out.price_low = r.price_low;
      out.price_high = r.price_high;
      out.interval_method = r.bandLabel;
      out.prediction_mode = r.mode;
      return out;
    });

    const csv = Papa.unparse(exportRows);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const base = (fileName ?? "predictions").replace(/\.csv$/i, "");
    a.download = `${base}_predicted.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const stats = useMemo(() => {
    if (results.length === 0) return null;
    const prices = results.map((r) => r.predicted_price).sort((a, b) => a - b);
    const sum = prices.reduce((a, b) => a + b, 0);
    const mid = Math.floor(prices.length / 2);
    const median =
      prices.length % 2 === 0 ? (prices[mid - 1] + prices[mid]) / 2 : prices[mid];
    return {
      mean: sum / prices.length,
      median,
      min: prices[0],
      max: prices[prices.length - 1],
    };
  }, [results]);

  const histogramData = useMemo(() => {
    if (results.length === 0) return [];
    const bins = [
      { label: "< ฿750", min: 0, max: 750, count: 0 },
      { label: "฿750–1.2k", min: 750, max: 1200, count: 0 },
      { label: "฿1.2k–1.8k", min: 1200, max: 1800, count: 0 },
      { label: "฿1.8k–2.5k", min: 1800, max: 2500, count: 0 },
      { label: "฿2.5k–4k", min: 2500, max: 4000, count: 0 },
      { label: "฿4k–7k", min: 4000, max: 7000, count: 0 },
      { label: "฿7k+", min: 7000, max: Infinity, count: 0 },
    ];
    for (const r of results) {
      const b = bins.find((x) => r.predicted_price >= x.min && r.predicted_price < x.max);
      if (b) b.count += 1;
    }
    return bins.map(({ label, count }) => ({ bucket: label, count }));
  }, [results]);

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return results.filter((r) => {
      if (modeFilter !== "ALL" && r.mode !== modeFilter) return false;
      if (!q) return true;
      return (
        r.id.toLowerCase().includes(q) ||
        r.name.toLowerCase().includes(q) ||
        r.neighbourhood.toLowerCase().includes(q) ||
        r.room_type.toLowerCase().includes(q)
      );
    });
  }, [results, modeFilter, searchQuery]);

  return (
    <div className="space-y-6">
      {/* Upload Card */}
      <div className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-lg font-bold text-slate-900">
              Batch CSV Price Prediction
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Upload any Airbnb listings or calendar CSV to the FastAPI backend. Rows with price history route to{" "}
              <span className="font-semibold text-emerald-700">Forecast</span>; new listings route to{" "}
              <span className="font-semibold text-indigo-700">Cold-Start Valuation (CQR)</span>.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={isRunning}
              onClick={() => loadSampleCsv("sample_mixed_forecast.csv")}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-rose-600 to-rose-500 px-4 py-2 text-xs font-semibold text-white shadow-sm shadow-rose-500/20 transition hover:brightness-105 disabled:opacity-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Try Mixed Sample (25 rows)
            </button>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => loadSampleCsv("sample_coldstart.csv")}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
            >
              <FileSpreadsheet className="h-3.5 w-3.5 text-indigo-600" />
              Cold-Start Sample
            </button>
            <a
              href={getSampleDownloadUrl("sample_coldstart.csv")}
              download="bangkok_airbnb_template.csv"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-600 transition hover:bg-slate-100"
            >
              <Download className="h-3.5 w-3.5" />
              Template CSV
            </a>
          </div>
        </div>

        {/* Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            const f = e.dataTransfer.files?.[0];
            if (f) handleFile(f);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-11 text-center transition-all ${
            isDragging
              ? "border-rose-500 bg-rose-50/60 scale-[0.995]"
              : "border-slate-200 bg-slate-50/60 hover:border-rose-300 hover:bg-rose-50/20"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFile(f);
              e.target.value = "";
            }}
          />
          {isRunning ? (
            <div className="flex flex-col items-center gap-3">
              <Loader2 className="h-8 w-8 animate-spin text-rose-600" />
              <div className="text-sm font-semibold text-slate-700">
                Running FastAPI LightGBM Prediction on {fileName}...
              </div>
              <div className="h-2 w-64 overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-rose-500 to-rose-600 transition-all duration-200"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          ) : (
            <>
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-white shadow-sm ring-1 ring-slate-200/80">
                <UploadCloud className="h-6 w-6 text-rose-500" />
              </div>
              <p className="mt-3 text-sm font-semibold text-slate-800">
                Drop your CSV file here, or{" "}
                <span className="text-rose-600 underline decoration-rose-300 underline-offset-2">
                  browse files
                </span>
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supports <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px]">listings.csv</code>, calendar dates (<code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px]">YYYY-MM-DD</code> or <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px]">M/D/YY</code>), and optional <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px]">hist_*</code> columns
              </p>
            </>
          )}
        </div>

        {error && (
          <div className="mt-4 flex items-center gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Results Section */}
      {report && stats && results.length > 0 && (
        <>
          {/* Validation & Routing Banner */}
          <div className="rounded-3xl border border-slate-200/80 bg-white p-5 shadow-sm">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-start gap-3">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
                  <CheckCircle2 className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-slate-900">
                    Predicted {report.totalRows.toLocaleString()} rows from{" "}
                    <span className="font-mono text-rose-600">{fileName}</span> in{" "}
                    <span className="font-mono font-bold">{report.inferenceTimeMs} ms</span>
                  </h3>
                  <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
                    <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-700 ring-1 ring-emerald-200/80">
                      Forecast Mode: {report.forecastRows.toLocaleString()} rows
                    </span>
                    <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-semibold text-indigo-700 ring-1 ring-indigo-200/80">
                      Cold-Start Mode: {report.coldStartRows.toLocaleString()} rows
                    </span>
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={handleDownloadCsv}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-800"
              >
                <Download className="h-4 w-4" />
                Download Predicted CSV
              </button>
            </div>

            {report.warnings.length > 0 && (
              <div className="mt-4 rounded-xl border border-amber-200/80 bg-amber-50/80 px-3.5 py-2.5 text-xs text-amber-800">
                {report.warnings.map((w, i) => (
                  <div key={i} className="flex items-center gap-1.5">
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* KPI Summary Cards */}
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            {[
              {
                label: "Mean Price",
                value: formatThb(stats.mean),
                sub: "arithmetic average / night",
                accent: "text-slate-900",
              },
              {
                label: "Median Price",
                value: formatThb(stats.median),
                sub: "50th percentile",
                accent: "text-rose-600",
              },
              {
                label: "Lowest Predicted",
                value: formatThb(stats.min),
                sub: "budget segment",
                accent: "text-slate-900",
              },
              {
                label: "Highest Predicted",
                value: formatThb(stats.max),
                sub: "luxury segment",
                accent: "text-slate-900",
              },
            ].map((kpi) => (
              <div
                key={kpi.label}
                className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm"
              >
                <div className="text-xs font-medium text-slate-500">{kpi.label}</div>
                <div className={`mt-1.5 font-mono text-2xl font-bold ${kpi.accent}`}>
                  {kpi.value}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-400">{kpi.sub}</div>
              </div>
            ))}
          </div>

          {/* Histogram */}
          <div className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
            <h3 className="text-sm font-bold text-slate-900">
              Predicted Price Distribution (THB / Night)
            </h3>
            <div className="mt-4 h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histogramData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                  <XAxis dataKey="bucket" tick={{ fontSize: 12, fill: "#64748b" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: "#64748b" }} />
                  <Tooltip
                    contentStyle={{
                      borderRadius: "12px",
                      borderColor: "#e2e8f0",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="count" name="Listings" fill="#e11d48" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Results Table */}
          <div className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
            <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <h3 className="text-sm font-bold text-slate-900">
                Prediction Preview{" "}
                <span className="font-normal text-slate-500">
                  (showing {Math.min(filteredRows.length, 100)} of{" "}
                  {filteredRows.length.toLocaleString()} rows)
                </span>
              </h3>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search ID, district, room..."
                    className="rounded-xl border border-slate-200 bg-slate-50/70 py-1.5 pl-8 pr-3 text-xs focus:border-rose-500 focus:bg-white focus:outline-none"
                  />
                </div>
                <div className="inline-flex rounded-xl bg-slate-100 p-0.5">
                  {(["ALL", "Forecast", "Cold-Start"] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setModeFilter(m)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                        modeFilter === m
                          ? "bg-white text-slate-900 shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2.5 pr-3 font-semibold">ID</th>
                    <th className="py-2.5 pr-3 font-semibold">District</th>
                    <th className="py-2.5 pr-3 font-semibold">Room Type</th>
                    <th className="py-2.5 pr-3 font-semibold">Date</th>
                    <th className="py-2.5 pr-3 font-semibold">Router Mode</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">Hist Ref</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">Predicted</th>
                    <th className="py-2.5 text-right font-semibold">Interval Band</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredRows.slice(0, 100).map((row) => (
                    <tr key={row.rowIndex} className="transition hover:bg-slate-50/90">
                      <td className="py-2.5 pr-3 font-mono text-slate-700">{row.id}</td>
                      <td className="py-2.5 pr-3 font-semibold text-slate-800">
                        {row.neighbourhood}
                      </td>
                      <td className="py-2.5 pr-3 text-slate-600">{row.room_type}</td>
                      <td className="py-2.5 pr-3 font-mono text-slate-500">{row.date}</td>
                      <td className="py-2.5 pr-3">
                        <span
                          className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                            row.mode === "Forecast"
                              ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200/80"
                              : "bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200/80"
                          }`}
                        >
                          {row.mode}
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono text-slate-500">
                        {row.hist_reference_price !== null
                          ? formatThb(row.hist_reference_price)
                          : "—"}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono font-bold text-slate-900">
                        {formatThb(row.predicted_price)}
                      </td>
                      <td className="py-2.5 text-right">
                        <div className="font-mono text-slate-600">
                          {formatThb(row.price_low)} – {formatThb(row.price_high)}
                        </div>
                        <div className="text-[10px] text-slate-400">{row.bandLabel}</div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
