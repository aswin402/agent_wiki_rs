//! Deterministic Write-Time Relative-Date Temporal Anchoring (pure `std` Rust, zero LLM calls).
//!
//! Resolves relative temporal expressions in conversational turns (`"yesterday"`,
//! `"the day before yesterday"`, `"two days ago"`, `"3 weeks ago"`, `"last Friday"`,
//! `"last weekend"`, `"last month"`, `"last year"`, `"next week"`) against the turn's
//! session calendar date (e.g. `[1:56 pm on 8 May, 2023]` or `[2023/05/20 (Sat) 02:21]`)
//! and formats canonical human + ISO date anchors so BM25+, Hypergraph Diffusion, and
//! 4-bit `Model2Vec` retrieval match exact date queries directly without an LLM!

use std::collections::BTreeSet;

/// Civil Gregorian calendar date (`year`, `month` 1..=12, `day` 1..=31).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalendarDate {
    /// Four-digit Gregorian year (e.g., `2023`).
    pub year: i32,
    /// Month `1..=12`.
    pub month: u8,
    /// Day of month `1..=31`.
    pub day: u8,
}

impl CalendarDate {
    /// Constructs a validated Gregorian calendar date.
    #[must_use]
    pub fn new(year: i32, month: u8, day: u8) -> Option<Self> {
        if !(1900..=2200).contains(&year) || !(1..=12).contains(&month) {
            return None;
        }
        let max_d = days_in_month(year, month);
        if day < 1 || day > max_d {
            return None;
        }
        Some(Self { year, month, day })
    }

    /// Converts Gregorian date to civil days since 1970-01-01 (Howard Hinnant algorithm).
    #[must_use]
    pub const fn to_epoch_days(self) -> i64 {
        let y = self.year as i64 - if self.month <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = self.month as u64;
        let d = self.day as u64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe.cast_signed() - 719_468
    }

    /// Converts epoch days since 1970-01-01 back to a Gregorian date.
    #[must_use]
    pub const fn from_epoch_days(days: i64) -> Self {
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let y = yoe.cast_signed() + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
        Self {
            year,
            month: m as u8,
            day: d as u8,
        }
    }

    /// Shifts this date by `delta_days` (positive or negative).
    #[must_use]
    pub const fn add_days(self, delta_days: i64) -> Self {
        Self::from_epoch_days(self.to_epoch_days() + delta_days)
    }

    /// Shifts this date by `delta_months`, clamping day to the target month's length.
    #[must_use]
    pub fn add_months(self, delta_months: i32) -> Self {
        let total = (self.year * 12 + i32::from(self.month) - 1) + delta_months;
        let year = total.div_euclid(12);
        let month = (total.rem_euclid(12) + 1) as u8;
        let day = self.day.min(days_in_month(year, month));
        Self { year, month, day }
    }

    /// Day of week: `0 = Sunday, 1 = Monday, ..., 6 = Saturday` (1970-01-01 was Thursday = 4).
    #[must_use]
    pub const fn weekday(self) -> u8 {
        (self.to_epoch_days() + 4).rem_euclid(7) as u8
    }

    /// Canonical human-readable format matching benchmark queries (`"7 May 2023"`).
    #[must_use]
    pub fn to_human(self) -> String {
        format!("{} {} {}", self.day, month_name(self.month), self.year)
    }

    /// ISO-8601 date string (`"2023-05-07"`).
    #[must_use]
    pub fn to_iso(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// Extracts a session calendar date anchor from bracketed or inline text
/// (supports `"8 May, 2023"`, `"May 8, 2023"`, `"2023/05/20"`, `"2023-05-20"`).
#[must_use]
pub fn extract_session_date(text: &str) -> Option<CalendarDate> {
    // 1. Check bracketed prefix first (`[1:56 pm on 8 May, 2023]` or `[2023/05/20 (Sat) 02:21]`).
    if let Some(start) = text.find('[')
        && let Some(rel_end) = text[start + 1..].find(']')
    {
        let inside = &text[start + 1..start + 1 + rel_end];
        if let Some(d) = parse_date_from_fragment(inside) {
            return Some(d);
        }
    }
    parse_date_from_fragment(text)
}

/// Resolves relative temporal expressions in `text` relative to `anchor`, returning
/// deduplicated canonical date strings (e.g., `["7 May 2023", "2023-05-07"]`).
#[must_use]
pub fn resolve_relative_dates(text: &str, anchor: CalendarDate) -> Vec<String> {
    const WEEKDAYS: [(&str, u8); 7] = [
        ("sunday", 0),
        ("monday", 1),
        ("tuesday", 2),
        ("wednesday", 3),
        ("thursday", 4),
        ("friday", 5),
        ("saturday", 6),
    ];
    let lower = text.to_ascii_lowercase();
    let mut resolved_dates: BTreeSet<CalendarDate> = BTreeSet::new();
    let mut extra_labels: BTreeSet<String> = BTreeSet::new();

    if contains_phrase(&lower, "the day before yesterday")
        || contains_phrase(&lower, "day before yesterday")
    {
        resolved_dates.insert(anchor.add_days(-2));
    } else if contains_phrase(&lower, "yesterday") {
        resolved_dates.insert(anchor.add_days(-1));
    }
    if contains_phrase(&lower, "tomorrow") {
        resolved_dates.insert(anchor.add_days(1));
    }
    if contains_phrase(&lower, "last week") {
        resolved_dates.insert(anchor.add_days(-7));
    }
    if contains_phrase(&lower, "next week") {
        resolved_dates.insert(anchor.add_days(7));
    }
    if contains_phrase(&lower, "last weekend") {
        // Resolve to the previous Saturday & Sunday strictly before `anchor`.
        let wd = i64::from(anchor.weekday());
        let days_back_sun = if wd == 0 { 7 } else { wd };
        resolved_dates.insert(anchor.add_days(-days_back_sun));
        resolved_dates.insert(anchor.add_days(-days_back_sun - 1));
    }
    if contains_phrase(&lower, "last month") {
        let prev_m = anchor.add_months(-1);
        extra_labels.insert(format!("{} {}", month_name(prev_m.month), prev_m.year));
    }
    if contains_phrase(&lower, "next month") {
        let next_m = anchor.add_months(1);
        extra_labels.insert(format!("{} {}", month_name(next_m.month), next_m.year));
    }
    if contains_phrase(&lower, "last year") {
        extra_labels.insert(format!("{}", anchor.year - 1));
    }

    // Resolve `last <weekday>` / `this past <weekday>` / `on <weekday>`.
    for &(wname, target_wd) in &WEEKDAYS {
        let pat1 = format!("last {wname}");
        let pat2 = format!("past {wname}");
        let short = &wname[..3];
        let pat3 = format!("last {short}");
        if contains_phrase(&lower, &pat1)
            || contains_phrase(&lower, &pat2)
            || contains_phrase(&lower, &pat3)
        {
            let cur_wd = i64::from(anchor.weekday());
            let mut back = (cur_wd - i64::from(target_wd)).rem_euclid(7);
            if back == 0 {
                back = 7;
            }
            resolved_dates.insert(anchor.add_days(-back));
        }
    }

    // Resolve `<N> days/weeks/months/years ago` (numeric or English word 1..=20).
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    for i in 0..words.len() {
        if words[i] == "ago" && i >= 2 {
            let unit = words[i - 1];
            if let Some(n) = parse_small_number(words[i - 2]) {
                match unit {
                    "day" | "days" => {
                        resolved_dates.insert(anchor.add_days(-i64::from(n)));
                    }
                    "week" | "weeks" => {
                        resolved_dates.insert(anchor.add_days(-i64::from(n) * 7));
                    }
                    "month" | "months" => {
                        let m = anchor.add_months(-n);
                        extra_labels.insert(format!("{} {}", month_name(m.month), m.year));
                    }
                    "year" | "years" => {
                        extra_labels.insert(format!("{}", anchor.year - n));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut out = Vec::new();
    for d in resolved_dates {
        out.push(d.to_human());
    }
    for lbl in extra_labels {
        out.push(lbl);
    }
    out
}

/// Resolves relative dates in `text` automatically using any embedded session date,
/// returning a compact suffix (`" [resolved_date: 7 May 2023]"`) or `None` if none apply.
#[must_use]
pub fn format_temporal_anchor_suffix(text: &str) -> Option<String> {
    let anchor = extract_session_date(text)?;
    let resolved = resolve_relative_dates(text, anchor);
    if resolved.is_empty() {
        return None;
    }
    Some(format!(" [resolved_date: {}]", resolved.join(", ")))
}

fn parse_date_from_fragment(frag: &str) -> Option<CalendarDate> {
    let tokens: Vec<&str> = frag
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();

    // Form 1: `YYYY MM DD` (from `2023/05/20` or `2023-05-20`).
    for win in tokens.windows(3) {
        if win[0].len() == 4
            && let (Ok(y), Ok(m), Ok(d)) = (
                win[0].parse::<i32>(),
                win[1].parse::<u8>(),
                win[2].parse::<u8>(),
            )
            && let Some(date) = CalendarDate::new(y, m, d)
        {
            return Some(date);
        }
    }
    // Form 2: `DD Month YYYY` (`8 May 2023`) or `Month DD YYYY` (`May 8 2023`).
    for win in tokens.windows(3) {
        if let Some(m) = parse_month_name(win[1])
            && let (Ok(d), Ok(y)) = (win[0].parse::<u8>(), win[2].parse::<i32>())
            && let Some(date) = CalendarDate::new(y, m, d)
        {
            return Some(date);
        }
        if let Some(m) = parse_month_name(win[0])
            && let (Ok(d), Ok(y)) = (win[1].parse::<u8>(), win[2].parse::<i32>())
            && let Some(date) = CalendarDate::new(y, m, d)
        {
            return Some(date);
        }
    }
    None
}

fn parse_month_name(s: &str) -> Option<u8> {
    match s.to_ascii_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

const fn month_name(m: u8) -> &'static str {
    match m {
        1 => "January",
        2 => "February",
        3 => "March",
        4 => "April",
        5 => "May",
        6 => "June",
        7 => "July",
        8 => "August",
        9 => "September",
        10 => "October",
        11 => "November",
        12 => "December",
        _ => "Unknown",
    }
}

const fn is_leap_year(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

const fn days_in_month(y: i32, m: u8) -> u8 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

fn parse_small_number(word: &str) -> Option<i32> {
    if let Ok(n) = word.parse::<i32>()
        && (1..=365).contains(&n)
    {
        return Some(n);
    }
    match word {
        "a" | "an" | "one" => Some(1),
        "two" | "couple" => Some(2),
        "three" | "few" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}

fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    let mut start = 0_usize;
    while let Some(pos) = haystack[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + phrase.len();
        let left_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_locomo_and_longmemeval_relative_dates_accurately() {
        let turn1 = "[1:56 pm on 8 May, 2023] I went to a LGBTQ support group yesterday.";
        let suf1 = format_temporal_anchor_suffix(turn1).expect("resolved yesterday");
        assert!(suf1.contains("7 May 2023"), "got: {suf1}");

        let turn2 = "[2023/05/20 (Sat) 02:21] We finished the charity run two weeks ago and celebrated last Friday.";
        let anchor2 = extract_session_date(turn2).expect("parse slash date");
        assert_eq!(anchor2, CalendarDate::new(2023, 5, 20).unwrap());
        let dates2 = resolve_relative_dates(turn2, anchor2);
        assert!(
            dates2.contains(&"6 May 2023".to_string()),
            "got: {dates2:?}"
        );
        assert!(
            dates2.contains(&"19 May 2023".to_string()),
            "got: {dates2:?}"
        );

        // Leap year check: 1 March 2024 - 1 day = 29 February 2024.
        let leap = CalendarDate::new(2024, 3, 1).unwrap().add_days(-1);
        assert_eq!(leap.to_human(), "29 February 2024");
    }
}
