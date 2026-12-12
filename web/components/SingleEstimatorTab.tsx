"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  Bath,
  BedDouble,
  Calendar,
  Check,
  Cpu,
  Home,
  MapPin,
  ShieldCheck,
  Sparkles,
  Users,
} from "lucide-react";
import {
  predictSingleListingApi,
  type SinglePredictionOutput,
} from "@/lib/apiClient";
import { getCalendarFeatures } from "@/lib/preprocess";
import type { ModelMetadata, SingleListingInput } from "@/lib/types";

interface Props {
  meta: ModelMetadata;
}

const RESPONSE_TIMES = [
  "within an hour",
  "within a few hours",
  "within a day",
  "a few days or more",
];

function formatThb(n: number): string {
  return `฿${Math.round(n).toLocaleString("en-US")}`;
}

export default function SingleEstimatorTab({ meta }: Props) {
  const defaultDistrict =
    meta.districts.find((d) => d.name === "Vadhana") ?? meta.districts[0];

  const [form, setForm] = useState<SingleListingInput>({
    neighbourhood_cleansed: defaultDistrict?.name ?? "Vadhana",
    room_type: "Entire home/apt",
    property_type: "Entire condo",
    accommodates: 2,
    beds: 1,
    bathrooms: 1,
    is_shared_bath: false,
    latitude: defaultDistrict?.lat ?? 13.73696,
    longitude: defaultDistrict?.lon ?? 100.57917,
    num_amenities: 24,
    has_pool: true,
    has_gym: true,
    has_kitchen: true,
    has_air_conditioning: true,
    has_parking: true,
    has_wifi: true,
    host_is_superhost: true,
    host_identity_verified: true,
    instant_bookable: true,
    years_as_host: 4,
    host_response_rate: 0.98,
    host_acceptance_rate: 0.92,
    host_response_time: "within an hour",
    review_scores_rating: 4.85,
    minimum_nights: 1,
    maximum_nights: 365,
    available: true,
    date: "2022-08-12", // Mother's Day Friday
  });

  const [prediction, setPrediction] = useState<SinglePredictionOutput | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);

  const selectedDistrictObj = useMemo(
    () => meta.districts.find((d) => d.name === form.neighbourhood_cleansed),
    [meta.districts, form.neighbourhood_cleansed]
  );

  useEffect(() => {
    const controller = new AbortController();
    setIsPredicting(true);
    setPredError(null);
    const timer = setTimeout(async () => {
      try {
        const res = await predictSingleListingApi(form, controller.signal);
        if (!controller.signal.aborted) setPrediction(res);
      } catch (err) {
        if (!controller.signal.aborted) {
          setPredError(
            err instanceof Error ? err.message : "Prediction failed."
          );
        }
      } finally {
        if (!controller.signal.aborted) setIsPredicting(false);
      }
    }, 100);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [form]);

  function handleDistrictChange(name: string) {
    const d = meta.districts.find((x) => x.name === name);
    setForm((prev) => ({
      ...prev,
      neighbourhood_cleansed: name,
      latitude: d?.lat ?? prev.latitude,
      longitude: d?.lon ?? prev.longitude,
    }));
  }

  // Uses the exact same holiday & weekend logic as the ONNX preprocessor
  const dateTag = useMemo(() => {
    if (!form.date) return null;
    const cal = getCalendarFeatures(form.date);
    if (cal.isHoliday === 1) {
      return {
        text: "Thai Holiday Period",
        color: "bg-amber-50 text-amber-800 ring-1 ring-amber-200/80",
      };
    }
    if (cal.isWeekend === 1) {
      return {
        text: "Fri / Sat Peak Night",
        color: "bg-rose-50 text-rose-700 ring-1 ring-rose-200/80",
      };
    }
    return {
      text: "Standard Weekday",
      color: "bg-slate-100 text-slate-600 ring-1 ring-slate-200/80",
    };
  }, [form.date]);

  // Dynamic position of point estimate inside [P10, P90] range meter
  const markerPct = useMemo(() => {
    if (!prediction) return 50;
    const span = Math.max(1, prediction.priceHigh - prediction.priceLow);
    const raw = ((prediction.price - prediction.priceLow) / span) * 100;
    return Math.min(92, Math.max(8, raw));
  }, [prediction]);

  const districtDeltaPct = useMemo(() => {
    if (!prediction || !selectedDistrictObj || selectedDistrictObj.median_price <= 0) {
      return null;
    }
    return Math.round(
      ((prediction.price - selectedDistrictObj.median_price) /
        selectedDistrictObj.median_price) *
        100
    );
  }, [prediction, selectedDistrictObj]);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: Structured Form Controls */}
      <div className="space-y-5 lg:col-span-7">
        {/* Card 1: Location & Property */}
        <section className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="mb-5 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-rose-50 text-rose-600">
                <MapPin className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  Location &amp; Property Type
                </h2>
                <p className="text-xs text-slate-500">
                  District centroid coordinates &amp; Bayesian-smoothed area tier
                </p>
              </div>
            </div>
            {selectedDistrictObj && (
              <span className="hidden rounded-full bg-slate-100 px-2.5 py-1 font-mono text-[11px] text-slate-600 sm:inline-block">
                {selectedDistrictObj.lat.toFixed(3)}, {selectedDistrictObj.lon.toFixed(3)}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-semibold text-slate-700">
                Bangkok District (50 Districts)
              </label>
              <select
                value={form.neighbourhood_cleansed}
                onChange={(e) => handleDistrictChange(e.target.value)}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50/50 px-3 py-2.5 text-sm text-slate-900 transition focus:border-rose-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-rose-500/15"
              >
                {meta.districts.map((d) => (
                  <option key={d.name} value={d.name}>
                    {d.name} (Median ฿{Math.round(d.median_price).toLocaleString()})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700">
                Property Type
              </label>
              <select
                value={form.property_type}
                onChange={(e) => setForm({ ...form, property_type: e.target.value })}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50/50 px-3 py-2.5 text-sm text-slate-900 transition focus:border-rose-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-rose-500/15"
              >
                {[...meta.kept_property_types, "Other"].map((pt) => (
                  <option key={pt} value={pt}>
                    {pt}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="mt-5">
            <label className="block text-xs font-semibold text-slate-700">
              Room Type
            </label>
            <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
              {meta.room_types.map((rt) => {
                const active = form.room_type === rt;
                return (
                  <button
                    key={rt}
                    type="button"
                    onClick={() => setForm({ ...form, room_type: rt })}
                    className={`rounded-xl border px-3 py-2.5 text-xs font-semibold transition-all ${
                      active
                        ? "border-rose-500 bg-rose-50 text-rose-700 shadow-sm ring-1 ring-rose-500/20"
                        : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:bg-slate-50"
                    }`}
                  >
                    {rt}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Card 2: Capacity & Amenities */}
        <section className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="mb-5 flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
              <Home className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                Capacity, Layout &amp; Amenities
              </h2>
              <p className="text-xs text-slate-500">
                Guest capacity &amp; bathrooms are top Cold-Start price drivers
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
            <div className="rounded-2xl bg-slate-50/80 p-3.5 ring-1 ring-slate-100">
              <div className="flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-600">
                  <Users className="h-3.5 w-3.5 text-slate-400" />
                  Guests
                </span>
                <span className="font-mono text-sm font-bold text-slate-900">
                  {form.accommodates}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={16}
                value={form.accommodates}
                onChange={(e) =>
                  setForm({ ...form, accommodates: Number(e.target.value) })
                }
                className="mt-2.5 w-full accent-rose-600"
              />
            </div>

            <div className="rounded-2xl bg-slate-50/80 p-3.5 ring-1 ring-slate-100">
              <div className="flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-600">
                  <BedDouble className="h-3.5 w-3.5 text-slate-400" />
                  Beds
                </span>
                <span className="font-mono text-sm font-bold text-slate-900">
                  {form.beds}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                value={form.beds}
                onChange={(e) => setForm({ ...form, beds: Number(e.target.value) })}
                className="mt-2.5 w-full accent-rose-600"
              />
            </div>

            <div className="rounded-2xl bg-slate-50/80 p-3.5 ring-1 ring-slate-100">
              <div className="flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-slate-600">
                  <Bath className="h-3.5 w-3.5 text-slate-400" />
                  Bathrooms
                </span>
                <span className="font-mono text-sm font-bold text-slate-900">
                  {form.bathrooms}
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={6}
                step={0.5}
                value={form.bathrooms}
                onChange={(e) =>
                  setForm({ ...form, bathrooms: Number(e.target.value) })
                }
                className="mt-2.5 w-full accent-rose-600"
              />
              <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-slate-600">
                <input
                  type="checkbox"
                  checked={form.is_shared_bath}
                  onChange={(e) =>
                    setForm({ ...form, is_shared_bath: e.target.checked })
                  }
                  className="rounded accent-rose-600"
                />
                Shared bathroom
              </label>
            </div>
          </div>

          <div className="mt-5 border-t border-slate-100 pt-5">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <label className="text-xs font-semibold text-slate-700">
                Key Amenities
              </label>
              <div className="flex items-center gap-3 text-xs">
                <span className="text-slate-500">Total Amenities Listed:</span>
                <input
                  type="range"
                  min={1}
                  max={60}
                  value={form.num_amenities}
                  onChange={(e) =>
                    setForm({ ...form, num_amenities: Number(e.target.value) })
                  }
                  className="w-24 accent-rose-600"
                />
                <span className="w-6 text-right font-mono font-bold text-slate-900">
                  {form.num_amenities}
                </span>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap gap-2">
              {(
                [
                  ["has_pool", "Swimming Pool"],
                  ["has_gym", "Gym / Fitness"],
                  ["has_kitchen", "Kitchen"],
                  ["has_air_conditioning", "Air Conditioning"],
                  ["has_parking", "Free Parking"],
                  ["has_wifi", "High-Speed WiFi"],
                ] as const
              ).map(([key, label]) => {
                const active = form[key];
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() =>
                      setForm((prev) => ({
                        ...prev,
                        [key]: !prev[key],
                      }))
                    }
                    className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold transition-all ${
                      active
                        ? "bg-slate-900 text-white shadow-sm"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200/80"
                    }`}
                  >
                    {active && <Check className="h-3.5 w-3.5 text-emerald-400" />}
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Card 3: Stay Date, Rules & Host Profile */}
        <section className="rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="mb-5 flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
              <Calendar className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                Stay Date, Rules &amp; Host Profile
              </h2>
              <p className="text-xs text-slate-500">
                Minimum stay, host tenure, and review status strongly affect pricing
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="block text-xs font-semibold text-slate-700">
                Target Night
              </label>
              <input
                type="date"
                value={form.date}
                onChange={(e) => setForm({ ...form, date: e.target.value })}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50/50 px-3 py-2 text-sm focus:border-rose-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-rose-500/15"
              />
              {dateTag && (
                <span
                  className={`mt-2 inline-block rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${dateTag.color}`}
                >
                  {dateTag.text}
                </span>
              )}
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <span className="font-semibold text-slate-700">Min Nights</span>
                <span className="font-mono font-bold text-slate-900">
                  {form.minimum_nights}n
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={30}
                value={form.minimum_nights}
                onChange={(e) =>
                  setForm({ ...form, minimum_nights: Number(e.target.value) })
                }
                className="mt-3 w-full accent-rose-600"
              />
              <div className="mt-2 flex justify-between text-xs">
                <span className="font-semibold text-slate-700">Host Tenure</span>
                <span className="font-mono font-bold text-slate-900">
                  {form.years_as_host} yrs
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={12}
                step={0.5}
                value={form.years_as_host}
                onChange={(e) =>
                  setForm({ ...form, years_as_host: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-rose-600"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <span className="font-semibold text-slate-700">Review Rating</span>
                <span className="font-mono font-bold text-slate-900">
                  {form.review_scores_rating !== null
                    ? `${form.review_scores_rating.toFixed(2)} ★`
                    : "No reviews"}
                </span>
              </div>
              <input
                type="range"
                min={3.0}
                max={5.0}
                step={0.05}
                disabled={form.review_scores_rating === null}
                value={form.review_scores_rating ?? 4.8}
                onChange={(e) =>
                  setForm({
                    ...form,
                    review_scores_rating: Number(e.target.value),
                  })
                }
                className="mt-3 w-full accent-rose-600 disabled:opacity-40"
              />
              <div className="mt-2.5 flex flex-col gap-1.5">
                <label className="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-slate-600">
                  <input
                    type="checkbox"
                    checked={form.review_scores_rating === null}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        review_scores_rating: e.target.checked ? null : 4.8,
                      })
                    }
                    className="rounded accent-rose-600"
                  />
                  New listing (no reviews yet)
                </label>
                <label className="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-slate-600">
                  <input
                    type="checkbox"
                    checked={form.host_is_superhost}
                    onChange={(e) =>
                      setForm({ ...form, host_is_superhost: e.target.checked })
                    }
                    className="rounded accent-rose-600"
                  />
                  Superhost badge
                </label>
              </div>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-4 border-t border-slate-100 pt-4">
            <div className="flex items-center gap-2">
              <label className="text-xs font-semibold text-slate-600">
                Response Time:
              </label>
              <select
                value={form.host_response_time}
                onChange={(e) =>
                  setForm({ ...form, host_response_time: e.target.value })
                }
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-rose-500 focus:outline-none"
              >
                {RESPONSE_TIMES.map((rt) => (
                  <option key={rt} value={rt}>
                    {rt}
                  </option>
                ))}
              </select>
            </div>
            <label className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-600">
              <input
                type="checkbox"
                checked={form.instant_bookable}
                onChange={(e) =>
                  setForm({ ...form, instant_bookable: e.target.checked })
                }
                className="rounded accent-rose-600"
              />
              Instant Bookable
            </label>
          </div>
        </section>
      </div>

      {/* Right: Sticky Live Prediction & Explainability */}
      <div className="space-y-5 lg:col-span-5">
        <div className="sticky top-28 space-y-5">
          {/* Hero Price Card */}
          <div className="relative overflow-hidden rounded-3xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-slate-800 p-6 text-white shadow-xl shadow-slate-900/10">
            <div className="pointer-events-none absolute -right-12 -top-12 h-40 w-40 rounded-full bg-rose-500/20 blur-3xl" />
            <div className="pointer-events-none absolute -bottom-12 -left-12 h-36 w-36 rounded-full bg-indigo-500/20 blur-3xl" />

            <div className="relative flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-white/10 px-3 py-1 text-xs font-semibold text-rose-200 ring-1 ring-white/15">
                <Sparkles className="h-3.5 w-3.5 text-rose-400" />
                Cold-Start Valuation
              </span>
              {prediction && (
                <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
                  <Cpu className="h-3 w-3 text-emerald-400" />
                  {prediction.inferenceTimeMs} ms
                </span>
              )}
            </div>

            {predError && (
              <div className="relative mt-4 flex items-center gap-2 rounded-xl bg-red-500/15 px-3 py-2 text-xs text-red-200 ring-1 ring-red-400/30">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>{predError}</span>
              </div>
            )}

            <div className="relative mt-5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Recommended Nightly Rate
              </div>
              <div className="mt-1.5 flex items-baseline gap-2.5">
                <span className="font-mono text-4xl font-extrabold tracking-tight text-white sm:text-5xl">
                  {prediction ? formatThb(prediction.price) : "—"}
                </span>
                <span className="text-sm font-medium text-slate-400">/ night</span>
                {isPredicting && (
                  <span className="ml-auto rounded-full bg-rose-500/20 px-2 py-0.5 text-[10px] font-medium text-rose-300">
                    updating
                  </span>
                )}
              </div>
            </div>

            {prediction && (
              <div className="relative mt-6 rounded-2xl bg-white/[0.06] p-4 ring-1 ring-white/10">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-300">
                    Calibrated {meta.cold_start_coverage_pct ?? 80}% Range (CQR P10–P90)
                  </span>
                  <span className="font-mono font-bold text-white">
                    {formatThb(prediction.priceLow)} – {formatThb(prediction.priceHigh)}
                  </span>
                </div>

                {/* Dynamic Range Gauge */}
                <div className="relative mt-3 h-2.5 w-full rounded-full bg-white/10">
                  <div className="h-full w-full rounded-full bg-gradient-to-r from-indigo-400/60 via-rose-500 to-amber-400/60 opacity-80" />
                  <div
                    className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-slate-900 bg-white shadow-md transition-all duration-300"
                    style={{ left: `${markerPct}%` }}
                    title={`Recommended: ${formatThb(prediction.price)}`}
                  />
                </div>
                <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
                  <span>P10 {formatThb(prediction.priceLow)}</span>
                  <span>P90 {formatThb(prediction.priceHigh)}</span>
                </div>

                {selectedDistrictObj && (
                  <div className="mt-3.5 flex items-center justify-between border-t border-white/10 pt-3 text-[11px] text-slate-300">
                    <span>
                      {selectedDistrictObj.name} Median:{" "}
                      <strong className="font-mono text-white">
                        {formatThb(selectedDistrictObj.median_price)}
                      </strong>
                    </span>
                    {districtDeltaPct !== null && (
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                          districtDeltaPct >= 0
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-rose-500/20 text-rose-300"
                        }`}
                      >
                        {districtDeltaPct >= 0 ? "+" : ""}
                        {districtDeltaPct}% vs area
                      </span>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Live Feature Attribution Card */}
          <div className="rounded-3xl border border-slate-200/80 bg-white p-5 shadow-sm">
            <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              Price Drivers (Counterfactual Ablation)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Live FastAPI ablation comparing each attribute against a baseline 2-guest
              Huai Khwang weekday condo (includes district centroid lat/lon).
            </p>

            {prediction && (
              <div className="mt-4 h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={prediction.contributions}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 6, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" horizontal={false} />
                    <XAxis
                      type="number"
                      tick={{ fontSize: 11, fill: "#64748b" }}
                      tickFormatter={(v) => `${v >= 0 ? "+" : ""}${v}`}
                    />
                    <YAxis
                      type="category"
                      dataKey="label"
                      width={142}
                      tick={{ fontSize: 10, fill: "#334155" }}
                    />
                    <ReferenceLine x={0} stroke="#94a3b8" />
                    <Tooltip
                      formatter={(val: number) => [
                        `${val >= 0 ? "+" : ""}${formatThb(val)}`,
                        "Price Impact",
                      ]}
                      contentStyle={{
                        borderRadius: "12px",
                        borderColor: "#e2e8f0",
                        fontSize: "12px",
                        boxShadow: "0 4px 12px rgba(15,23,42,0.08)",
                      }}
                    />
                    <Bar dataKey="deltaThb" radius={[5, 5, 5, 5]} barSize={18}>
                      {prediction.contributions.map((entry, idx) => (
                        <Cell
                          key={idx}
                          fill={entry.deltaThb >= 0 ? "#10b981" : "#f43f5e"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
