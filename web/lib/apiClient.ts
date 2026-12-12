"use client";

import type {
  BatchValidationReport,
  ModelMetadata,
  PredictionRowResult,
  SingleListingInput,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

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

async function parseError(res: Response, fallback: string): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `${fallback} (HTTP ${res.status})`;
}

export async function fetchMetadata(): Promise<ModelMetadata> {
  const res = await fetch(`${API_BASE_URL}/metadata`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(await parseError(res, "Failed to load metadata from FastAPI"));
  }
  return res.json();
}

export async function predictSingleListingApi(
  input: SingleListingInput,
  signal?: AbortSignal
): Promise<SinglePredictionOutput> {
  const res = await fetch(`${API_BASE_URL}/predict/single`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseError(res, "Prediction request failed"));
  }
  return res.json();
}

export async function predictCsvFileApi(file: File): Promise<{
  predictions: PredictionRowResult[];
  report: BatchValidationReport;
}> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE_URL}/predict/batch`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    throw new Error(await parseError(res, "Batch prediction failed"));
  }
  return res.json();
}

export async function fetchSampleCsvFile(sampleName: string): Promise<File> {
  const res = await fetch(`${API_BASE_URL}/samples/${sampleName}`);
  if (!res.ok) {
    throw new Error(await parseError(res, "Failed to fetch sample CSV"));
  }
  const blob = await res.blob();
  return new File([blob], sampleName, { type: "text/csv" });
}

export function getSampleDownloadUrl(sampleName: string): string {
  return `${API_BASE_URL}/samples/${sampleName}`;
}
