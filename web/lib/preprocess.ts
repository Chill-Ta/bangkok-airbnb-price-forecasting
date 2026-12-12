import type { ModelMetadata, SingleListingInput } from "./types";

const ROOM_TYPES = [
  "Entire home/apt",
  "Hotel room",
  "Private room",
  "Shared room",
];

const RESPONSE_TIME_MAP: Record<string, number> = {
  "within an hour": 0,
  "within a few hours": 1,
  "within a day": 2,
  "a few days or more": 3,
};

const THAI_HOLIDAY_MONTH_DAYS = new Set([
  "1-1",
  "4-13",
  "4-14",
  "4-15",
  "7-13",
  "7-14",
  "7-15",
  "7-16",
  "7-17",
  "7-28",
  "7-29",
  "7-30",
  "7-31",
  "8-12",
  "8-13",
  "8-14",
  "12-5",
  "12-10",
  "12-31",
]);

function parseNumber(val: unknown): number | null {
  if (val === null || val === undefined) return null;
  if (typeof val === "number") return Number.isFinite(val) ? val : null;
  const s = String(val).trim().replace(/,/g, "");
  if (!s || s.toLowerCase() === "nan" || s.toLowerCase() === "null") return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function parsePercent(val: unknown): number | null {
  if (val === null || val === undefined) return null;
  const s = String(val).trim().replace(/%$/, "");
  const n = parseNumber(s);
  if (n === null) return null;
  return n > 1.0 ? n / 100.0 : n;
}

function parseBool(val: unknown): number {
  if (typeof val === "boolean") return val ? 1 : 0;
  if (typeof val === "number") return val > 0 ? 1 : 0;
  const s = String(val ?? "").trim().toLowerCase();
  if (["t", "true", "1", "yes", "y"].includes(s)) return 1;
  return 0;
}

function parseBathrooms(
  bathroomsVal: unknown,
  bathroomsTextVal: unknown
): { bathrooms: number | null; isShared: number } {
  const text = String(bathroomsTextVal ?? "").trim();
  const isShared = /shared/i.test(text) ? 1 : 0;

  const direct = parseNumber(bathroomsVal);
  if (direct !== null) return { bathrooms: direct, isShared };

  const match = text.match(/(\d+\.?\d*)/);
  if (match) return { bathrooms: Number(match[1]), isShared };
  if (/half/i.test(text)) return { bathrooms: 0.5, isShared };
  return { bathrooms: null, isShared };
}

/**
 * Parse Python list literals (e.g. `["Chef's kitchen", '55" TV, Netflix']`)
 * or JSON arrays with 100% parity to Python's `ast.literal_eval`.
 */
export function parseAmenities(raw: unknown): string[] {
  if (!raw) return [];
  const s = String(raw).trim();
  if (!s) return [];

  // Fast path: valid JSON array
  if (s.startsWith("[") && s.endsWith("]")) {
    try {
      const arr = JSON.parse(s);
      if (Array.isArray(arr)) {
        return arr.map((x) => String(x).trim().toLowerCase()).filter(Boolean);
      }
    } catch {
      // Fall through to Python-list quote-aware parser
    }

    // Quote-aware parser for Python list literals containing mixed ' and "
    const items: string[] = [];
    const inner = s.slice(1, -1);
    let i = 0;
    const n = inner.length;
    while (i < n) {
      while (i < n && (inner[i] === " " || inner[i] === "," || inner[i] === "\t")) i++;
      if (i >= n) break;
      const ch = inner[i];
      if (ch === "'" || ch === '"') {
        const quote = ch;
        i++;
        let buf = "";
        while (i < n) {
          if (inner[i] === "\\" && i + 1 < n) {
            buf += inner[i + 1];
            i += 2;
          } else if (inner[i] === quote) {
            i++;
            break;
          } else {
            buf += inner[i];
            i++;
          }
        }
        const cleaned = buf.trim().toLowerCase();
        if (cleaned) items.push(cleaned);
      } else {
        let buf = "";
        while (i < n && inner[i] !== ",") {
          buf += inner[i];
          i++;
        }
        const cleaned = buf.trim().toLowerCase();
        if (cleaned) items.push(cleaned);
      }
    }
    if (items.length > 0) return items;
  }

  return s
    .replace(/^\[|\]$/g, "")
    .split(",")
    .map((x) => x.trim().replace(/^["']|["']$/g, "").toLowerCase())
    .filter(Boolean);
}

function hasAmenity(items: string[], kind: string): number {
  for (const item of items) {
    if (kind === "pool") {
      if (item.includes("pool") && !item.includes("whirlpool") && !item.includes("pool table"))
        return 1;
    } else if (kind === "gym") {
      if (item.includes("gym") || item.includes("fitness")) return 1;
    } else if (kind === "kitchen") {
      if (item.includes("kitchen")) return 1;
    } else if (kind === "air_conditioning") {
      if (item.includes("air conditioning") || item.includes("ac -") || item === "ac")
        return 1;
    } else if (kind === "parking") {
      if (
        item.includes("parking") &&
        !item.includes("no parking") &&
        !item.includes("paid parking off")
      )
        return 1;
    } else if (kind === "wifi") {
      if (item.includes("wifi") || item.includes("wi-fi")) return 1;
    }
  }
  return 0;
}

/**
 * Parse flexible date formats: YYYY-MM-DD, M/D/YY, M/D/YYYY
 */
export function parseFlexibleDate(raw: unknown): Date | null {
  if (!raw) return null;
  const s = String(raw).trim();
  if (!s) return null;

  // YYYY-MM-DD
  const iso = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
  if (iso) {
    return new Date(Date.UTC(Number(iso[1]), Number(iso[2]) - 1, Number(iso[3])));
  }

  // M/D/YY or M/D/YYYY (e.g. carlendar_test.csv "8/1/22")
  const slash = s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{2,4})$/);
  if (slash) {
    let year = Number(slash[3]);
    if (year < 100) year += 2000;
    return new Date(Date.UTC(year, Number(slash[1]) - 1, Number(slash[2])));
  }

  const fallback = new Date(s);
  return Number.isNaN(fallback.getTime()) ? null : fallback;
}

export function getCalendarFeatures(dateStr: unknown): {
  dayOfWeek: number;
  isWeekend: number;
  isHoliday: number;
} {
  const dt = parseFlexibleDate(dateStr);
  if (!dt) return { dayOfWeek: 0, isWeekend: 0, isHoliday: 0 };
  // JS getUTCDay(): 0=Sun, 1=Mon..6=Sat -> Python dayofweek: 0=Mon..6=Sun
  const pyDow = (dt.getUTCDay() + 6) % 7;
  const isWeekend = pyDow === 4 || pyDow === 5 ? 1 : 0;
  const mdKey = `${dt.getUTCMonth() + 1}-${dt.getUTCDate()}`;
  const isHoliday = THAI_HOLIDAY_MONTH_DAYS.has(mdKey) ? 1 : 0;
  return { dayOfWeek: pyDow, isWeekend, isHoliday };
}

/**
 * Build the 35-feature Float32 vector for the Valuation (Cold-Start) Model
 * from the interactive single-listing form.
 */
export function buildValuationVectorFromForm(
  input: SingleListingInput,
  meta: ModelMetadata
): Float32Array {
  const cal = getCalendarFeatures(input.date);
  const keptSet = new Set(meta.kept_property_types);
  const propGrouped = keptSet.has(input.property_type) ? input.property_type : "Other";
  const nbTe = meta.neighbourhood_te[input.neighbourhood_cleansed] ?? meta.global_mean;
  const propTe = meta.property_type_te[propGrouped] ?? meta.global_mean;

  const rtLower = input.host_response_time.trim().toLowerCase();
  const hasRt = rtLower in RESPONSE_TIME_MAP;
  const rtOrd = hasRt ? RESPONSE_TIME_MAP[rtLower] : 2;

  const reviewMissing = input.review_scores_rating === null ? 1 : 0;
  const reviewVal =
    input.review_scores_rating !== null
      ? input.review_scores_rating
      : meta.medians["review_scores_rating"] ?? 4.8;

  const map: Record<string, number> = {
    accommodates: input.accommodates,
    beds: input.beds,
    bathrooms: input.bathrooms,
    is_shared_bath: input.is_shared_bath ? 1 : 0,
    latitude: input.latitude,
    longitude: input.longitude,
    num_amenities: input.num_amenities,
    has_pool: input.has_pool ? 1 : 0,
    has_gym: input.has_gym ? 1 : 0,
    has_kitchen: input.has_kitchen ? 1 : 0,
    has_air_conditioning: input.has_air_conditioning ? 1 : 0,
    has_parking: input.has_parking ? 1 : 0,
    has_wifi: input.has_wifi ? 1 : 0,
    host_is_superhost: input.host_is_superhost ? 1 : 0,
    host_identity_verified: input.host_identity_verified ? 1 : 0,
    instant_bookable: input.instant_bookable ? 1 : 0,
    years_as_host: input.years_as_host,
    host_response_rate: input.host_response_rate,
    host_acceptance_rate: input.host_acceptance_rate,
    host_response_time_ordinal: rtOrd,
    host_response_time_missing: hasRt ? 0 : 1,
    review_scores_rating: reviewVal,
    review_missing: reviewMissing,
    minimum_nights: input.minimum_nights,
    maximum_nights: input.maximum_nights,
    available: input.available ? 1 : 0,
    day_of_week: cal.dayOfWeek,
    is_weekend: cal.isWeekend,
    is_holiday_weekend: cal.isHoliday,
    "room_type_Entire home/apt": input.room_type === "Entire home/apt" ? 1 : 0,
    "room_type_Hotel room": input.room_type === "Hotel room" ? 1 : 0,
    "room_type_Private room": input.room_type === "Private room" ? 1 : 0,
    "room_type_Shared room": input.room_type === "Shared room" ? 1 : 0,
    neighbourhood_cleansed_te: nbTe,
    property_type_grouped_te: propTe,
  };

  const vec = new Float32Array(meta.valuation_features.length);
  for (let i = 0; i < meta.valuation_features.length; i++) {
    vec[i] = map[meta.valuation_features[i]] ?? 0;
  }
  return vec;
}

export interface ParsedCsvRowFeatures {
  valuationVec: Float32Array;
  hasHistory: boolean;
  histMap: Record<string, number>;
  histReferencePrice: number | null;
  display: {
    id: string;
    name: string;
    neighbourhood: string;
    room_type: string;
    date: string;
  };
}

/**
 * Parse a single arbitrary CSV row (handles dirty data, missing columns,
 * multiple naming conventions, and detects whether historical price stats exist).
 * Uses O(C) lowercase column lookup instead of O(C^2) key scanning.
 */
export function buildFeaturesFromCsvRow(
  row: Record<string, string>,
  meta: ModelMetadata,
  rowIndex = 0
): ParsedCsvRowFeatures {
  // Build O(C) lowercase lookup map once per row
  const lowerMap = new Map<string, string>();
  for (const [k, v] of Object.entries(row)) {
    if (v !== undefined && v !== "") {
      lowerMap.set(k.toLowerCase(), v);
    }
  }

  const get = (...keys: string[]): string | undefined => {
    for (const k of keys) {
      const val = lowerMap.get(k.toLowerCase());
      if (val !== undefined) return val;
    }
    return undefined;
  };

  const med = meta.medians;
  const cal = getCalendarFeatures(get("date", "stay_date", "checkin_date"));

  const nb = (get("neighbourhood_cleansed", "neighbourhood", "district") ?? "").trim();
  const districtObj = meta.districts.find(
    (d) => d.name.toLowerCase() === nb.toLowerCase()
  );
  const nbCanonical = districtObj ? districtObj.name : nb;

  const lat = parseNumber(get("latitude", "lat")) ?? districtObj?.lat ?? med["latitude"] ?? 13.7367;
  const lon = parseNumber(get("longitude", "lon", "lng")) ?? districtObj?.lon ?? med["longitude"] ?? 100.5608;

  const { bathrooms, isShared } = parseBathrooms(get("bathrooms"), get("bathrooms_text"));
  const amenitiesItems = parseAmenities(get("amenities"));

  const numAmenities =
    parseNumber(get("num_amenities")) ?? amenitiesItems.length;
  const hasPool =
    get("has_pool") !== undefined ? parseBool(get("has_pool")) : hasAmenity(amenitiesItems, "pool");
  const hasGym =
    get("has_gym") !== undefined ? parseBool(get("has_gym")) : hasAmenity(amenitiesItems, "gym");
  const hasKitchen =
    get("has_kitchen") !== undefined ? parseBool(get("has_kitchen")) : hasAmenity(amenitiesItems, "kitchen");
  const hasAc =
    get("has_air_conditioning") !== undefined
      ? parseBool(get("has_air_conditioning"))
      : hasAmenity(amenitiesItems, "air_conditioning");
  const hasParking =
    get("has_parking") !== undefined ? parseBool(get("has_parking")) : hasAmenity(amenitiesItems, "parking");
  const hasWifi =
    get("has_wifi") !== undefined ? parseBool(get("has_wifi")) : hasAmenity(amenitiesItems, "wifi");

  // Years as host
  let yearsAsHost = parseNumber(get("years_as_host"));
  if (yearsAsHost === null) {
    const hsDate = parseFlexibleDate(get("host_since"));
    const refDate = parseFlexibleDate(meta.reference_date) ?? new Date(Date.UTC(2022, 7, 1));
    if (hsDate) {
      yearsAsHost = (refDate.getTime() - hsDate.getTime()) / (1000 * 60 * 60 * 24 * 365.25);
    } else {
      yearsAsHost = med["years_as_host"] ?? 5.3;
    }
  }

  const rawRt = (get("host_response_time") ?? "").trim().toLowerCase();
  const hasRt = rawRt in RESPONSE_TIME_MAP;
  const rtOrd = hasRt ? RESPONSE_TIME_MAP[rawRt] : 2;

  const rawReview = parseNumber(get("review_scores_rating", "rating"));
  const reviewMissing = rawReview === null ? 1 : 0;

  const roomType = (get("room_type") ?? "Entire home/apt").trim();
  const propTypeRaw = (get("property_type") ?? "Other").trim();
  const keptSet = new Set(meta.kept_property_types);
  const propGrouped = keptSet.has(propTypeRaw) ? propTypeRaw : "Other";

  const nbTe = meta.neighbourhood_te[nbCanonical] ?? meta.global_mean;
  const propTe = meta.property_type_te[propGrouped] ?? meta.global_mean;

  const valMap: Record<string, number> = {
    accommodates: parseNumber(get("accommodates")) ?? med["accommodates"] ?? 2,
    beds: parseNumber(get("beds")) ?? med["beds"] ?? 1,
    bathrooms: bathrooms ?? med["bathrooms"] ?? 1,
    is_shared_bath: isShared,
    latitude: lat,
    longitude: lon,
    num_amenities: numAmenities,
    has_pool: hasPool,
    has_gym: hasGym,
    has_kitchen: hasKitchen,
    has_air_conditioning: hasAc,
    has_parking: hasParking,
    has_wifi: hasWifi,
    host_is_superhost: parseBool(get("host_is_superhost")),
    host_identity_verified: parseBool(get("host_identity_verified")),
    instant_bookable: parseBool(get("instant_bookable")),
    years_as_host: yearsAsHost,
    host_response_rate: parsePercent(get("host_response_rate")) ?? med["host_response_rate"] ?? 1.0,
    host_acceptance_rate: parsePercent(get("host_acceptance_rate")) ?? med["host_acceptance_rate"] ?? 1.0,
    host_response_time_ordinal: rtOrd,
    host_response_time_missing: hasRt ? 0 : 1,
    review_scores_rating: rawReview ?? med["review_scores_rating"] ?? 4.8,
    review_missing: reviewMissing,
    minimum_nights: parseNumber(get("minimum_nights")) ?? med["minimum_nights"] ?? 1,
    maximum_nights: parseNumber(get("maximum_nights")) ?? med["maximum_nights"] ?? 365,
    available: get("available") !== undefined ? parseBool(get("available")) : 1,
    day_of_week: cal.dayOfWeek,
    is_weekend: cal.isWeekend,
    is_holiday_weekend: cal.isHoliday,
    "room_type_Entire home/apt": roomType === ROOM_TYPES[0] ? 1 : 0,
    "room_type_Hotel room": roomType === ROOM_TYPES[1] ? 1 : 0,
    "room_type_Private room": roomType === ROOM_TYPES[2] ? 1 : 0,
    "room_type_Shared room": roomType === ROOM_TYPES[3] ? 1 : 0,
    neighbourhood_cleansed_te: nbTe,
    property_type_grouped_te: propTe,
  };

  const valuationVec = new Float32Array(meta.valuation_features.length);
  for (let i = 0; i < meta.valuation_features.length; i++) {
    valuationVec[i] = valMap[meta.valuation_features[i]] ?? 0;
  }

  // Detect historical price columns (supports both hist_* and july_* or last_price / median_price)
  const histLast = parseNumber(get("hist_last_price", "july_last_price", "last_price"));
  const histMed = parseNumber(get("hist_median_price", "july_median_price", "median_price"));
  const histMean = parseNumber(get("hist_mean_price", "july_mean_price", "mean_price", "avg_price"));
  const anchor = histLast ?? histMed ?? histMean;

  const display = {
    id: get("id", "listing_id") ?? `row_${rowIndex + 1}`,
    name: get("name", "listing_name") ?? "Untitled Listing",
    neighbourhood: nbCanonical || "Bangkok",
    room_type: roomType,
    date: get("date", "stay_date", "checkin_date") ?? "2022-08-10",
  };

  if (anchor === null || anchor <= 0) {
    return {
      valuationVec,
      hasHistory: false,
      histMap: {},
      histReferencePrice: null,
      display,
    };
  }

  const hMean = histMean ?? anchor;
  const hMed = histMed ?? anchor;
  const hMin = parseNumber(get("hist_min_price", "july_min_price")) ?? Math.min(anchor, hMed);
  const hMax = parseNumber(get("hist_max_price", "july_max_price")) ?? Math.max(anchor, hMed);
  const hStd = parseNumber(get("hist_std_price", "july_std_price")) ?? 0;
  const hRange = parseNumber(get("hist_price_range", "july_price_range")) ?? Math.max(0, hMax - hMin);
  const hCv = parseNumber(get("hist_price_cv", "july_price_cv")) ?? (hMean > 0 ? hStd / hMean : 0);
  const hWe = parseNumber(get("hist_weekend_mean", "july_weekend_mean")) ?? hMean;
  const hWd = parseNumber(get("hist_weekday_mean", "july_weekday_mean")) ?? hMean;

  const histMap: Record<string, number> = {
    hist_last_price: histLast ?? anchor,
    hist_last_7d_mean: parseNumber(get("hist_last_7d_mean", "july_last_7d_mean")) ?? anchor,
    hist_last_7d_median: parseNumber(get("hist_last_7d_median", "july_last_7d_median")) ?? hMed,
    hist_mean_price: hMean,
    hist_median_price: hMed,
    hist_std_price: hStd,
    hist_min_price: hMin,
    hist_max_price: hMax,
    hist_price_range: hRange,
    hist_price_cv: hCv,
    hist_n_unique: parseNumber(get("hist_n_unique", "july_n_unique")) ?? 1,
    hist_trend_ratio: parseNumber(get("hist_trend_ratio", "price_trend_ratio")) ?? 1.0,
    hist_weekend_mean: hWe,
    hist_weekday_mean: hWd,
    hist_weekend_ratio:
      parseNumber(get("hist_weekend_ratio", "listing_weekend_ratio")) ??
      (hWd > 0 ? Math.min(2.0, Math.max(0.5, hWe / hWd)) : 1.0),
    hist_dow_price: parseNumber(get("hist_dow_price", "july_dow_price")) ?? hMed,
  };

  return {
    valuationVec,
    hasHistory: true,
    histMap,
    histReferencePrice: anchor,
    display,
  };
}

export function buildForecastVector(
  valuationVec: Float32Array,
  histMap: Record<string, number>,
  meta: ModelMetadata
): Float32Array {
  const nVal = meta.valuation_features.length;
  const nFc = meta.forecast_features.length;
  const vec = new Float32Array(nFc);
  vec.set(valuationVec, 0);
  for (let i = nVal; i < nFc; i++) {
    const featName = meta.forecast_features[i];
    vec[i] = histMap[featName] ?? 0;
  }
  return vec;
}
