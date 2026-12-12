"use client";

import React, { useMemo, useState } from "react";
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
  Award,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import type { ModelMetadata } from "@/lib/types";

interface Props {
  meta: ModelMetadata;
}

export default function ModelInsightsTab({ meta }: Props) {
  const [fiModel, setFiModel] = useState<"forecast" | "valuation">("valuation");

  const topDistricts = useMemo(() => {
    return [...meta.districts]
      .filter((d) => d.listing_count >= 50)
      .sort((a, b) => b.median_price - a.median_price)
      .slice(0, 12);
  }, [meta.districts]);

  const fiData =
    fiModel === "forecast"
      ? meta.feature_importance_forecast
      : meta.feature_importance_valuation;

  const coldStartBench = meta.benchmarks.find((b) => b.mode === "Cold-Start");
  const totalOnnxMb = Object.values(meta.model_sizes_mb)
    .reduce((a, b) => a + b, 0)
    .toFixed(2);

  return (
    <div className="space-y-6">
      {/* Dataset & Architecture Overview KPIs */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Training Records</span>
            <Database className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-slate-900">
            {meta.eda.total_calendar_rows.toLocaleString()}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            {meta.eda.unique_listings.toLocaleString()} listings • {meta.eda.pct_constant_price}% static
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Forecast RMSE</span>
            <TrendingUp className="h-4 w-4 text-emerald-500" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-emerald-600">
            ฿{meta.benchmarks[0]?.rmse.toFixed(2)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            Dynamic-only (13.5%): ฿{meta.forecast_dynamic_rmse?.toFixed(2) ?? "150.40"}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Cold-Start (Unseen)</span>
            <Layers className="h-4 w-4 text-indigo-500" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-indigo-600">
            ฿{coldStartBench?.rmse.toLocaleString("en-US", { minimumFractionDigits: 2 }) ?? "1,191.31"}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            0% ID overlap • CQR cov {meta.cold_start_coverage_pct ?? 80.0}%
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Model Footprint</span>
            <Cpu className="h-4 w-4 text-rose-500" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold text-rose-600">
            {totalOnnxMb} MB
          </div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            4 LightGBM models in FastAPI
          </div>
        </div>
      </div>

      {/* Benchmark Table */}
      <div className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="mb-4 flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-rose-50 text-rose-600">
            <Award className="h-5 w-5" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Leakage-Free Model Benchmark Comparison
            </h3>
            <p className="text-xs text-slate-500">
              Forecast models evaluated chronologically on Jul 25–31 (118,120 rows);
              Cold-Start Valuation evaluated on a strict GroupSplit (20% unseen listing IDs).
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-semibold">Model</th>
                <th className="py-2.5 pr-4 font-semibold">Eval Split</th>
                <th className="py-2.5 pr-4 text-right font-semibold">RMSE (THB)</th>
                <th className="py-2.5 pr-4 text-right font-semibold">MAE (THB)</th>
                <th className="py-2.5 pr-4 text-right font-semibold">R²</th>
                <th className="py-2.5 font-semibold">Key Statistical Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {meta.benchmarks.map((b, i) => (
                <tr
                  key={b.model}
                  className={
                    i === 0
                      ? "bg-emerald-50/50 font-medium"
                      : b.mode === "Cold-Start"
                      ? "bg-indigo-50/35"
                      : "hover:bg-slate-50/70"
                  }
                >
                  <td className="py-2.5 pr-4 text-slate-900">
                    {i === 0 && (
                      <span className="mr-1.5 inline-block rounded bg-emerald-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
                        BEST
                      </span>
                    )}
                    {b.model}
                  </td>
                  <td className="py-2.5 pr-4">
                    <span className="inline-flex whitespace-nowrap rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-700">
                      {b.eval_split ?? b.mode}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono font-bold text-slate-900">
                    {b.rmse.toLocaleString("en-US", { minimumFractionDigits: 2 })}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono text-slate-600">
                    {b.mae.toLocaleString("en-US", { minimumFractionDigits: 2 })}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono text-slate-600">
                    {b.r2.toFixed(4)}
                  </td>
                  <td className="py-2.5 text-slate-600">{b.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Feature Importance */}
        <div className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900">
              Top Feature Importances (% Gain)
            </h3>
            <div className="flex rounded-xl bg-slate-100 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setFiModel("valuation")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  fiModel === "valuation"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600"
                }`}
              >
                Cold-Start
              </button>
              <button
                type="button"
                onClick={() => setFiModel("forecast")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  fiModel === "forecast"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600"
                }`}
              >
                Forecast
              </button>
            </div>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={fiData}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
                <XAxis type="number" unit="%" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={150}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, "Gain Share"]}
                  contentStyle={{ borderRadius: "12px", borderColor: "#e2e8f0", fontSize: "12px" }}
                />
                <Bar
                  dataKey="importance_pct"
                  fill={fiModel === "forecast" ? "#059669" : "#4f46e5"}
                  radius={[0, 6, 6, 0]}
                  barSize={16}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Top Districts by Median Price */}
        <div className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <h3 className="mb-4 text-sm font-bold text-slate-900">
            Top 12 Bangkok Districts by Median Nightly Price (≥ 50 listings)
          </h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topDistricts}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  tickFormatter={(v) => `฿${v}`}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={120}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip
                  formatter={(v: number) => [
                    `฿${Math.round(v).toLocaleString()}`,
                    "Median Price",
                  ]}
                  contentStyle={{ borderRadius: "12px", borderColor: "#e2e8f0", fontSize: "12px" }}
                />
                <Bar dataKey="median_price" fill="#e11d48" radius={[0, 6, 6, 0]} barSize={16} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Engineering Highlights */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="rounded-3xl border border-slate-200/80 bg-white p-5 shadow-sm">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-rose-50 text-rose-600">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <h4 className="mt-3 text-sm font-bold text-slate-900">
            Zero-Leakage GroupSplit &amp; Rolling-Origin
          </h4>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Cold-Start is evaluated on 20% unseen listing IDs (0% overlap) while Forecast
            uses strictly past-only rolling windows (Jul 1–10 → 11–17, Jul 1–17 → 18–24,
            Jul 1–24 → 25–31).
          </p>
        </div>

        <div className="rounded-3xl border border-slate-200/80 bg-white p-5 shadow-sm">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <Layers className="h-5 w-5" />
          </div>
          <h4 className="mt-3 text-sm font-bold text-slate-900">
            Duan Smearing + CQR Calibration
          </h4>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Corrects log-retransformation bias (smearing={meta.valuation_smearing ?? 1.07})
            and calibrates P10–P90 quantiles via Conformalized Quantile Regression to hit{" "}
            {meta.cold_start_coverage_pct ?? 80.0}% true coverage on unseen listings.
          </p>
        </div>

        <div className="rounded-3xl border border-slate-200/80 bg-white p-5 shadow-sm">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
            <Cpu className="h-5 w-5" />
          </div>
          <h4 className="mt-3 text-sm font-bold text-slate-900">
            Listing-Level Bayesian Smoothing
          </h4>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Target encoding (<code className="rounded bg-slate-100 px-1">m=20</code>) is fit
            on unique listing counts rather than 31× calendar rows so low-volume districts
            shrink properly toward the Bangkok prior.
          </p>
        </div>
      </div>

      {/* Statistical Rigor Checklist */}
      <div className="rounded-3xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-800 p-6 text-white shadow-lg">
        <h4 className="text-sm font-bold">Statistical &amp; Engineering Guarantees</h4>
        <div className="mt-3.5 grid grid-cols-1 gap-2.5 text-xs text-slate-300 sm:grid-cols-2">
          {[
            "True Cold-Start evaluation via GroupShuffleSplit (0% listing-ID leakage)",
            "Conformalized Quantile Regression (CQR) calibrated to 80.0% unseen coverage",
            "Transparent Dynamic-Only Forecast benchmark (฿150.40 vs ฿336.74 Naive Last-Price)",
            "Listing-level Bayesian target encoding (m=20) preventing small-district overfitting",
            "Duan's smearing estimator correcting Jensen's inequality bias on log1p targets",
            "Native LightGBM models serialized with joblib and served via FastAPI",
          ].map((item) => (
            <div key={item} className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
              <span>{item}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
