export interface DistrictInfo {
  name: string;
  lat: number;
  lon: number;
  median_price: number;
  mean_price: number;
  listing_count: number;
  te_value: number;
}

export interface BenchmarkRow {
  model: string;
  mode: string;
  eval_split?: string;
  rmse: number;
  mae: number;
  r2: number;
  notes: string;
}

export interface FeatureImportanceItem {
  feature: string;
  importance_pct: number;
}

export interface ModelMetadata {
  version: string;
  reference_date: string;
  clip_min?: number;
  clip_max?: number;
  valuation_features: string[];
  forecast_features: string[];
  hist_features: string[];
  valuation_transform: "log1p" | "none";
  valuation_smearing?: number;
  valuation_cqr_q?: number;
  cold_start_coverage_pct?: number;
  forecast_transform: "log1p" | "none";
  forecast_dynamic_rmse?: number;
  forecast_dyn_p80_pct?: number;
  forecast_all_p90_thb?: number;
  room_types: string[];
  global_mean: number;
  global_median: number;
  medians: Record<string, number>;
  kept_property_types: string[];
  neighbourhood_te: Record<string, number>;
  property_type_te: Record<string, number>;
  districts: DistrictInfo[];
  model_sizes_mb: Record<string, number>;
  benchmarks: BenchmarkRow[];
  feature_importance_valuation: FeatureImportanceItem[];
  feature_importance_forecast: FeatureImportanceItem[];
  eda: {
    total_calendar_rows: number;
    unique_listings: number;
    pct_constant_price: number;
    median_price: number;
    mean_price: number;
    min_price: number;
    max_price: number;
  };
}

export interface SingleListingInput {
  neighbourhood_cleansed: string;
  room_type: string;
  property_type: string;
  accommodates: number;
  beds: number;
  bathrooms: number;
  is_shared_bath: boolean;
  latitude: number;
  longitude: number;
  num_amenities: number;
  has_pool: boolean;
  has_gym: boolean;
  has_kitchen: boolean;
  has_air_conditioning: boolean;
  has_parking: boolean;
  has_wifi: boolean;
  host_is_superhost: boolean;
  host_identity_verified: boolean;
  instant_bookable: boolean;
  years_as_host: number;
  host_response_rate: number; // 0..1
  host_acceptance_rate: number; // 0..1
  host_response_time: string;
  review_scores_rating: number | null;
  minimum_nights: number;
  maximum_nights: number;
  available: boolean;
  date: string; // YYYY-MM-DD
}

export interface PredictionRowResult {
  rowIndex: number;
  id: string;
  name: string;
  neighbourhood: string;
  room_type: string;
  date: string;
  mode: "Forecast" | "Cold-Start";
  bandLabel: "CQR P10–P90" | "Empirical ±Err";
  predicted_price: number;
  price_low: number;
  price_high: number;
  hist_reference_price: number | null;
  rawRow: Record<string, string>;
}

export interface BatchValidationReport {
  totalRows: number;
  forecastRows: number;
  coldStartRows: number;
  detectedColumns: string[];
  missingOptionalColumns: string[];
  warnings: string[];
  inferenceTimeMs: number;
}
