//! Spatio-Temporal Coordinates & Haversine Distance Primitives (`Hyper-Extract`
//! `AutoSpatioTemporalGraph`-inspired, 100% pure-`std` safe Rust).
//!
//! Attaches optional WGS84 `(lat, lon)` coordinates and/or hierarchical region/zone labels
//! (e.g. `region = "eu-west/frankfurt"`, `zone = "eu-west-1a"`) to any hypergraph [`crate::model::Node`],
//! supporting exact Haversine great-circle radius queries, bounding-box queries, and hierarchical
//! region prefix matching inside [`crate::retrieval::MetadataFilter`].

use crate::io::json::JsonValue;

/// Mean Earth radius in kilometers (IUGG / WGS84 standard).
const EARTH_MEAN_RADIUS_KM: f64 = 6_371.008_8;

/// Optional spatial coordinate and/or hierarchical geographic scope attached to a node.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoLocation {
    /// Optional WGS84 latitude in degrees (`[-90.0, 90.0]`).
    pub lat: Option<f64>,
    /// Optional WGS84 longitude in degrees (`[-180.0, 180.0]`).
    pub lon: Option<f64>,
    /// Optional canonical or hierarchical region label (e.g. `"us-east"`, `"eu-west/frankfurt"`).
    pub region: Option<String>,
    /// Optional datacenter / availability zone / site sub-scope (e.g. `"us-east-1a"`).
    pub zone: Option<String>,
}

impl GeoLocation {
    /// Creates a coordinate-grounded [`GeoLocation`] clamping latitude to `[-90, 90]`
    /// and longitude to `[-180, 180]`.
    #[must_use]
    pub const fn coords(lat: f64, lon: f64) -> Self {
        Self {
            lat: Some(lat.clamp(-90.0, 90.0)),
            lon: Some(lon.clamp(-180.0, 180.0)),
            region: None,
            zone: None,
        }
    }

    /// Creates a region-only [`GeoLocation`] without explicit latitude/longitude coordinates.
    #[must_use]
    pub fn region(region: impl Into<String>) -> Self {
        let r = region.into().trim().to_ascii_lowercase();
        Self {
            lat: None,
            lon: None,
            region: if r.is_empty() { None } else { Some(r) },
            zone: None,
        }
    }

    /// Attaches a canonical/hierarchical region label.
    #[must_use]
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        let r = region.into().trim().to_ascii_lowercase();
        self.region = if r.is_empty() { None } else { Some(r) };
        self
    }

    /// Attaches a datacenter/availability-zone/site sub-scope.
    #[must_use]
    pub fn with_zone(mut self, zone: impl Into<String>) -> Self {
        let z = zone.into().trim().to_ascii_lowercase();
        self.zone = if z.is_empty() { None } else { Some(z) };
        self
    }

    /// Returns `true` if no coordinates, region, or zone are populated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lat.is_none() && self.lon.is_none() && self.region.is_none() && self.zone.is_none()
    }

    /// Computes exact Haversine great-circle distance in kilometers to `(other_lat, other_lon)`
    /// if both `lat` and `lon` are populated.
    #[must_use]
    pub fn distance_km(&self, other_lat: f64, other_lon: f64) -> Option<f64> {
        let (lat, lon) = (self.lat?, self.lon?);
        Some(haversine_km(lat, lon, other_lat, other_lon))
    }

    /// Returns `true` when coordinates are present and lie within `[min_lat, max_lat] x [min_lon, max_lon]`.
    #[must_use]
    pub fn in_bbox(&self, min_lat: f64, min_lon: f64, max_lat: f64, max_lon: f64) -> bool {
        let (Some(lat), Some(lon)) = (self.lat, self.lon) else {
            return false;
        };
        let (lo_lat, hi_lat) = if min_lat <= max_lat {
            (min_lat, max_lat)
        } else {
            (max_lat, min_lat)
        };
        let (lo_lon, hi_lon) = if min_lon <= max_lon {
            (min_lon, max_lon)
        } else {
            (max_lon, min_lon)
        };
        lat >= lo_lat && lat <= hi_lat && lon >= lo_lon && lon <= hi_lon
    }

    /// Checks exact or hierarchical prefix region match (case-insensitive).
    ///
    /// For example, `region = "eu-west/frankfurt"` matches both `"eu-west"` and `"eu-west/frankfurt"`,
    /// while `"eu-west-2"` does NOT falsely match `"eu-west"`.
    #[must_use]
    pub fn matches_region(&self, target: &str) -> bool {
        let Some(ref actual) = self.region else {
            return false;
        };
        let a = actual.trim().to_ascii_lowercase();
        let t = target.trim().to_ascii_lowercase();
        if a == t {
            return true;
        }
        a.strip_prefix(&t)
            .is_some_and(|rest| rest.starts_with('/') || rest.starts_with(':'))
    }

    /// Serializes this [`GeoLocation`] to a deterministic [`JsonValue`].
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut fields = Vec::new();
        if let Some(lat) = self.lat {
            fields.push(("lat", JsonValue::Number(lat)));
        }
        if let Some(lon) = self.lon {
            fields.push(("lon", JsonValue::Number(lon)));
        }
        if let Some(ref r) = self.region {
            fields.push(("region", JsonValue::String(r.clone())));
        }
        if let Some(ref z) = self.zone {
            fields.push(("zone", JsonValue::String(z.clone())));
        }
        JsonValue::object(fields)
    }

    /// Parses a [`GeoLocation`] from a persisted [`JsonValue`] object.
    #[must_use]
    pub fn from_json(val: &JsonValue) -> Option<Self> {
        let lat = val.field("lat").and_then(JsonValue::as_f64);
        let lon = val.field("lon").and_then(JsonValue::as_f64);
        let region = val
            .field("region")
            .and_then(JsonValue::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let zone = val
            .field("zone")
            .and_then(JsonValue::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let geo = Self {
            lat: lat.map(|v| v.clamp(-90.0, 90.0)),
            lon: lon.map(|v| v.clamp(-180.0, 180.0)),
            region,
            zone,
        };
        if geo.is_empty() { None } else { Some(geo) }
    }
}

/// Computes exact WGS84 Haversine great-circle distance in kilometers between two coordinates.
#[must_use]
pub fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r_lat1 = lat1.to_radians();
    let r_lat2 = lat2.to_radians();
    let d_lat = (lat2 - lat1).to_radians();
    let d_lon = (lon2 - lon1).to_radians();
    let sin_lat = (d_lat * 0.5).sin();
    let sin_lon = (d_lon * 0.5).sin();
    let a = (sin_lat * sin_lat + r_lat1.cos() * r_lat2.cos() * sin_lon * sin_lon).clamp(0.0, 1.0);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());
    EARTH_MEAN_RADIUS_KM * c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haversine_and_hierarchical_regions_work_accurately() {
        // San Francisco to Oakland is ~13.5 km; SF to Tokyo is ~8,280 km.
        let sf = GeoLocation::coords(37.7749, -122.4194)
            .with_region("us-west/california")
            .with_zone("us-west-1a");
        let oak_dist = sf.distance_km(37.8044, -122.2712).expect("coords");
        assert!(
            (10.0..=18.0).contains(&oak_dist),
            "expected ~13.5 km SF-Oakland, got {oak_dist:.2}"
        );
        let tokyo_dist = sf.distance_km(35.6762, 139.6503).expect("coords");
        assert!(
            (8_100.0..=8_500.0).contains(&tokyo_dist),
            "expected ~8280 km SF-Tokyo, got {tokyo_dist:.1}"
        );

        assert!(sf.in_bbox(37.0, -123.0, 38.5, -121.0));
        assert!(!sf.in_bbox(40.0, -75.0, 41.0, -73.0));
        assert!(sf.matches_region("us-west"));
        assert!(sf.matches_region("us-west/california"));
        assert!(!sf.matches_region("us-east"));
        assert!(!sf.matches_region("us"));

        let roundtrip = GeoLocation::from_json(&sf.to_json()).expect("roundtrip");
        assert_eq!(roundtrip, sf);
    }
}
