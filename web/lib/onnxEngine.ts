"use client";

import type * as ortTypes from "onnxruntime-web";
import {
  buildFeaturesFromCsvRow,
  buildForecastVector,
  buildValuationVectorFromForm,
} from "./preprocess";
import type {
  BatchValidationReport,
  ModelMetadata,
  PredictionRowResult,
  SingleListingInput,
} from "./types";

interface LoadedEngine {
  ort: typeof ortTypes;
  meta: ModelMetadata;
  valSession: ortTypes.InferenceSession;
  valP10Session: ortTypes.InferenceSession;
  valP90Session: ortTypes.InferenceSession;
  fcSession: ortTypes.InferenceSession;
}

let enginePromise: Promise<LoadedEngine> | null = null;

function invertValuationPoint(raw: number, meta: ModelMetadata): number {
  const clipMin = meta.clip_min ?? 100;
  const clipMax = meta.clip_max ?? 20000;
  const smearing = meta.valuation_smearing ?? 1.0;
  const val = meta.valuation_transform === "log1p" ? Math.expm1(raw) * smearing : raw;
  return Math.max(clipMin, Math.min(clipMax, val));
}

function invertValuationQuantile(
  raw: number,
  cqrOffset: number,
  meta: ModelMetadata
): number {
  const clipMin = meta.clip_min ?? 100;
  const clipMax = meta.clip_max ?? 20000;
  const val =
    meta.valuation_transform === "log1p"
      ? Math.expm1(raw + cqrOffset)
      : raw + cqrOffset;
  return Math.max(clipMin, Math.min(clipMax, val));
}

function invertForecast(raw: number, meta: ModelMetadata): number {
  const clipMin = meta.clip_min ?? 100;
  const clipMax = meta.clip_max ?? 20000;
  const val = meta.forecast_transform === "log1p" ? Math.expm1(raw) : raw;
  return Math.max(clipMin, Math.min(clipMax, val));
}

export function resetOnnxEngine(): void {
  enginePromise = null;
}

export async function getOnnxEngine(): Promise<LoadedEngine> {
  if (enginePromise) return enginePromise;

  enginePromise = (async () => {
    const ort = await import("onnxruntime-web");
    // Self-hosted WASM files in /public/ort/ for zero external CDN dependency on Vercel
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;

    const metaRes = await fetch("/models/metadata.json");
    if (!metaRes.ok) {
      throw new Error(`Failed to load model metadata (${metaRes.status})`);
    }
    const meta: ModelMetadata = await metaRes.json();

    const sessionOpts: ortTypes.InferenceSession.SessionOptions = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    };

    const [valSession, valP10Session, valP90Session, fcSession] =
      await Promise.all([
        ort.InferenceSession.create("/models/model_valuation.onnx", sessionOpts),
        ort.InferenceSession.create("/models/model_valuation_p10.onnx", sessionOpts),
        ort.InferenceSession.create("/models/model_valuation_p90.onnx", sessionOpts),
        ort.InferenceSession.create("/models/model_forecast.onnx", sessionOpts),
      ]);

    return {
      ort,
      meta,
      valSession,
      valP10Session,
      valP90Session,
      fcSession,
    };
  })().catch((err) => {
    // Never cache a permanently rejected Promise so users can retry
    enginePromise = null;
    throw err;
  });

  return enginePromise;
}

async function runSessionBatch(
  ort: typeof ortTypes,
  session: ortTypes.InferenceSession,
  flatData: Float32Array,
  nRows: number,
  nCols: number
): Promise<Float32Array> {
  if (nRows === 0) return new Float32Array(0);
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", flatData, [nRows, nCols]);
  const outputMap = await session.run({ [inputName]: tensor });
  const firstOut = outputMap[session.outputNames[0]];
  return firstOut.data as Float32Array;
}

export interface FeatureContribution {
  label: string;
  deltaThb: number;
}

export interface SinglePredictionOutput {
  price: number;
  priceLow: number;
  priceHigh: number;
  contributions: FeatureContribution[];
  inferenceTimeMs: number;
}

/**
 * Predict a single listing with P10-P90 interval + live counterfactual
 * feature contributions (ablation vs typical Bangkok listing baseline).
 */
export async function predictSingleListing(
  input: SingleListingInput
): Promise<SinglePredictionOutput> {
  const t0 = performance.now();
  const { ort, meta, valSession, valP10Session, valP90Session } =
    await getOnnxEngine();

  const nCols = meta.valuation_features.length;
  const baseVec = buildValuationVectorFromForm(input, meta);

  // Build counterfactual variants in a single batched ONNX call for instant attribution
  const refDistrict =
    meta.districts.find((d) => d.name === "Huai Khwang") ?? meta.districts[0];
  const refListing: SingleListingInput = {
    ...input,
    neighbourhood_cleansed: refDistrict?.name ?? "Huai Khwang",
    latitude: refDistrict?.lat ?? 13.76933,
    longitude: refDistrict?.lon ?? 100.57845,
    room_type: "Entire home/apt",
    accommodates: 2,
    beds: 1,
    bathrooms: 1,
    is_shared_bath: false,
    has_pool: false,
    has_gym: false,
    has_kitchen: false,
    has_parking: false,
    host_is_superhost: false,
    date: "2022-08-10", // Regular Wednesday
  };

  const variants: { label: string; vec: Float32Array }[] = [
    { label: "__ACTUAL__", vec: baseVec },
    {
      label: `District (${input.neighbourhood_cleansed})`,
      vec: buildValuationVectorFromForm(
        {
          ...input,
          neighbourhood_cleansed: refListing.neighbourhood_cleansed,
          latitude: refListing.latitude,
          longitude: refListing.longitude,
        },
        meta
      ),
    },
    {
      label: `Room Type (${input.room_type})`,
      vec: buildValuationVectorFromForm(
        { ...input, room_type: refListing.room_type },
        meta
      ),
    },
    {
      label: `Capacity (${input.accommodates} guests, ${input.beds} beds, ${input.bathrooms} baths)`,
      vec: buildValuationVectorFromForm(
        { ...input, accommodates: 2, beds: 1, bathrooms: 1, is_shared_bath: false },
        meta
      ),
    },
    {
      label: "Amenities (Pool / Gym / Kitchen / Parking)",
      vec: buildValuationVectorFromForm(
        {
          ...input,
          has_pool: false,
          has_gym: false,
          has_kitchen: false,
          has_parking: false,
          num_amenities: Math.min(input.num_amenities, 12),
        },
        meta
      ),
    },
    {
      label: "Host Profile (Superhost / Rating / Exp)",
      vec: buildValuationVectorFromForm(
        {
          ...input,
          host_is_superhost: false,
          review_scores_rating: 4.8,
          years_as_host: meta.medians["years_as_host"] ?? 5.3,
        },
        meta
      ),
    },
    {
      label: "Stay Rules & Date (Min Nights / Weekend)",
      vec: buildValuationVectorFromForm(
        { ...input, date: "2022-08-10", minimum_nights: 1 },
        meta
      ),
    },
  ];

  const batchFlat = new Float32Array(variants.length * nCols);
  variants.forEach((v, idx) => batchFlat.set(v.vec, idx * nCols));

  const [pointOut, p10Out, p90Out] = await Promise.all([
    runSessionBatch(ort, valSession, batchFlat, variants.length, nCols),
    runSessionBatch(ort, valP10Session, baseVec, 1, nCols),
    runSessionBatch(ort, valP90Session, baseVec, 1, nCols),
  ]);

  const cqrQ = meta.valuation_cqr_q ?? 0;
  const actualPrice = invertValuationPoint(pointOut[0], meta);
  const rawLow = invertValuationQuantile(p10Out[0], -cqrQ, meta);
  const rawHigh = invertValuationQuantile(p90Out[0], cqrQ, meta);

  // Enforce monotonicity only (no arbitrary +-8% distortion)
  const priceLow = Math.min(rawLow, actualPrice);
  const priceHigh = Math.max(rawHigh, actualPrice);

  const contributions: FeatureContribution[] = variants
    .slice(1)
    .map((v, i) => {
      const cfPrice = invertValuationPoint(pointOut[i + 1], meta);
      return {
        label: v.label,
        deltaThb: Math.round(actualPrice - cfPrice),
      };
    })
    .sort((a, b) => Math.abs(b.deltaThb) - Math.abs(a.deltaThb));

  return {
    price: Math.round(actualPrice),
    priceLow: Math.round(priceLow),
    priceHigh: Math.round(priceHigh),
    contributions,
    inferenceTimeMs: Math.round((performance.now() - t0) * 10) / 10,
  };
}

/**
 * Predict an uploaded CSV batch with Automatic Dual-Model Routing:
 * - Rows WITH historical price columns -> Forecast Model (model_forecast.onnx)
 * - Rows WITHOUT historical price columns -> Cold-Start Valuation Model + P10/P90
 */
export async function predictCsvBatch(
  rows: Record<string, string>[],
  onProgress?: (pct: number) => void
): Promise<{
  predictions: PredictionRowResult[];
  report: BatchValidationReport;
}> {
  const t0 = performance.now();
  const { ort, meta, valSession, valP10Session, valP90Session, fcSession } =
    await getOnnxEngine();

  const detectedColumns = rows.length > 0 ? Object.keys(rows[0]) : [];
  const lowerCols = new Set(detectedColumns.map((c) => c.toLowerCase()));

  const recommendedCols = [
    "neighbourhood_cleansed",
    "room_type",
    "accommodates",
    "beds",
    "bathrooms_text",
    "date",
  ];
  const missingOptionalColumns = recommendedCols.filter(
    (c) => !lowerCols.has(c)
  );

  const warnings: string[] = [];
  if (missingOptionalColumns.length > 0) {
    warnings.push(
      `Missing optional columns (${missingOptionalColumns.join(", ")}) were safely imputed with Bangkok training medians.`
    );
  }

  const nValCols = meta.valuation_features.length;
  const nFcCols = meta.forecast_features.length;

  // Step 1: Preprocess all rows & partition into Cold-Start vs Forecast
  const coldIndices: number[] = [];
  const fcIndices: number[] = [];
  const parsedRows = rows.map((row, idx) => {
    const parsed = buildFeaturesFromCsvRow(row, meta, idx);
    if (parsed.hasHistory) {
      fcIndices.push(idx);
    } else {
      coldIndices.push(idx);
    }
    return parsed;
  });

  if (onProgress) onProgress(25);

  const predictions: PredictionRowResult[] = new Array(rows.length);
  const cqrQ = meta.valuation_cqr_q ?? 0;
  const clipMin = meta.clip_min ?? 100;
  const clipMax = meta.clip_max ?? 20000;
  const fcDynPct = meta.forecast_dyn_p80_pct ?? 0.025;
  const fcFloorThb = Math.max(15, meta.forecast_all_p90_thb ?? 25);

  // Step 2: Run Cold-Start Valuation Model (+ CQR-calibrated P10/P90) in chunks
  const CHUNK_SIZE = 2000;
  for (let start = 0; start < coldIndices.length; start += CHUNK_SIZE) {
    const slice = coldIndices.slice(start, start + CHUNK_SIZE);
    const flat = new Float32Array(slice.length * nValCols);
    slice.forEach((rowIdx, i) => {
      flat.set(parsedRows[rowIdx].valuationVec, i * nValCols);
    });

    const [pOut, p10Out, p90Out] = await Promise.all([
      runSessionBatch(ort, valSession, flat, slice.length, nValCols),
      runSessionBatch(ort, valP10Session, flat, slice.length, nValCols),
      runSessionBatch(ort, valP90Session, flat, slice.length, nValCols),
    ]);

    slice.forEach((rowIdx, i) => {
      const r = rows[rowIdx];
      const disp = parsedRows[rowIdx].display;
      const pred = invertValuationPoint(pOut[i], meta);
      const low = Math.min(invertValuationQuantile(p10Out[i], -cqrQ, meta), pred);
      const high = Math.max(invertValuationQuantile(p90Out[i], cqrQ, meta), pred);
      predictions[rowIdx] = {
        rowIndex: rowIdx,
        id: disp.id,
        name: disp.name,
        neighbourhood: disp.neighbourhood,
        room_type: disp.room_type,
        date: disp.date,
        mode: "Cold-Start",
        bandLabel: "CQR P10–P90",
        predicted_price: Math.round(pred * 100) / 100,
        price_low: Math.round(low * 100) / 100,
        price_high: Math.round(high * 100) / 100,
        hist_reference_price: null,
        rawRow: r,
      };
    });

    if (onProgress) {
      const frac = (start + slice.length) / Math.max(1, rows.length);
      onProgress(25 + Math.round(frac * 35));
    }
  }

  // Step 3: Run Forecast Model on rows WITH historical prices in chunks
  for (let start = 0; start < fcIndices.length; start += CHUNK_SIZE) {
    const slice = fcIndices.slice(start, start + CHUNK_SIZE);
    const flat = new Float32Array(slice.length * nFcCols);
    slice.forEach((rowIdx, i) => {
      const pr = parsedRows[rowIdx];
      const fcVec = buildForecastVector(pr.valuationVec, pr.histMap, meta);
      flat.set(fcVec, i * nFcCols);
    });

    const fcOut = await runSessionBatch(ort, fcSession, flat, slice.length, nFcCols);

    slice.forEach((rowIdx, i) => {
      const r = rows[rowIdx];
      const pr = parsedRows[rowIdx];
      const disp = pr.display;
      const pred = invertForecast(fcOut[i], meta);
      // Empirical residual band from holdout validation (tighter for static-history listings)
      const isStatic = (pr.histMap.hist_n_unique ?? 1) <= 1 && (pr.histMap.hist_std_price ?? 0) === 0;
      const band = isStatic ? fcFloorThb : Math.max(fcFloorThb, pred * fcDynPct);
      predictions[rowIdx] = {
        rowIndex: rowIdx,
        id: disp.id,
        name: disp.name,
        neighbourhood: disp.neighbourhood,
        room_type: disp.room_type,
        date: disp.date,
        mode: "Forecast",
        bandLabel: "Empirical ±Err",
        predicted_price: Math.round(pred * 100) / 100,
        price_low: Math.round(Math.max(clipMin, pred - band) * 100) / 100,
        price_high: Math.round(Math.min(clipMax, pred + band) * 100) / 100,
        hist_reference_price: pr.histReferencePrice,
        rawRow: r,
      };
    });

    if (onProgress) {
      const frac = (start + slice.length) / Math.max(1, rows.length);
      onProgress(60 + Math.round(frac * 40));
    }
  }

  if (onProgress) onProgress(100);

  return {
    predictions,
    report: {
      totalRows: rows.length,
      forecastRows: fcIndices.length,
      coldStartRows: coldIndices.length,
      detectedColumns,
      missingOptionalColumns,
      warnings,
      inferenceTimeMs: Math.round((performance.now() - t0) * 10) / 10,
    },
  };
}
