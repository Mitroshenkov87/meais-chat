use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicenseDecision {
    Allowed,
    Unknown,
    NonCommercial,
    Copyleft,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LicenseGate {
    pub allow_unknown: bool,
    pub allow_non_commercial: bool,
    pub allow_copyleft: bool,
}

impl Default for LicenseGate {
    fn default() -> Self {
        Self {
            allow_unknown: false,
            allow_non_commercial: false,
            allow_copyleft: false,
        }
    }
}

impl LicenseGate {
    pub fn permissive() -> Self {
        Self::default()
    }

    pub fn evaluate(&self, spdx_expression: &str) -> LicenseDecision {
        let tokens = tokenize(spdx_expression);
        if tokens.is_empty() {
            return LicenseDecision::Unknown;
        }
        let mut parser = ExpressionParser {
            tokens,
            position: 0,
        };
        let decision = parser.parse_or();
        if parser.position == parser.tokens.len() {
            decision
        } else {
            LicenseDecision::Unknown
        }
    }

    pub fn allows(&self, spdx_expression: &str) -> bool {
        match self.evaluate(spdx_expression) {
            LicenseDecision::Allowed => true,
            LicenseDecision::Unknown => self.allow_unknown,
            LicenseDecision::NonCommercial => self.allow_non_commercial,
            LicenseDecision::Copyleft => self.allow_copyleft,
        }
    }
}

struct ExpressionParser {
    tokens: Vec<String>,
    position: usize,
}

impl ExpressionParser {
    fn parse_or(&mut self) -> LicenseDecision {
        let mut decision = self.parse_and();
        while self.consume("OR") {
            let right = self.parse_and();
            decision = least_restrictive(decision, right);
        }
        decision
    }

    fn parse_and(&mut self) -> LicenseDecision {
        let mut decision = self.parse_primary();
        while self.consume("AND") {
            let right = self.parse_primary();
            decision = decision.max(right);
        }
        decision
    }

    fn parse_primary(&mut self) -> LicenseDecision {
        if self.consume("(") {
            let decision = self.parse_or();
            if !self.consume(")") {
                return LicenseDecision::Unknown;
            }
            return decision;
        }
        let Some(identifier) = self.tokens.get(self.position).cloned() else {
            return LicenseDecision::Unknown;
        };
        if matches!(identifier.as_str(), ")" | "AND" | "OR" | "WITH") {
            return LicenseDecision::Unknown;
        }
        self.position += 1;
        if self.consume("WITH") {
            if self.tokens.get(self.position).is_some() {
                self.position += 1;
            } else {
                return LicenseDecision::Unknown;
            }
        }
        classify_identifier(&identifier)
    }

    fn consume(&mut self, expected: &str) -> bool {
        if self.tokens.get(self.position).map(String::as_str) == Some(expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }
}

fn tokenize(expression: &str) -> Vec<String> {
    expression
        .replace('(', " ( ")
        .replace(')', " ) ")
        .split_whitespace()
        .map(|token| {
            if token.eq_ignore_ascii_case("and")
                || token.eq_ignore_ascii_case("or")
                || token.eq_ignore_ascii_case("with")
            {
                token.to_ascii_uppercase()
            } else {
                token.to_string()
            }
        })
        .collect()
}

fn classify_identifier(identifier: &str) -> LicenseDecision {
    let normalized = identifier.trim().to_ascii_uppercase();
    if normalized.is_empty() {
        return LicenseDecision::Unknown;
    }
    if normalized.contains("NONCOMMERCIAL")
        || normalized.contains("-NC")
        || normalized.starts_with("CC-BY-NC")
    {
        return LicenseDecision::NonCommercial;
    }
    if normalized.contains("AGPL")
        || normalized.contains("GPL")
        || normalized.contains("LGPL")
        || normalized.starts_with("CC-BY-SA")
        || normalized.starts_with("EPL-")
        || normalized.starts_with("EUPL-")
        || normalized.starts_with("SSPL-")
    {
        return LicenseDecision::Copyleft;
    }
    let base = normalized.strip_suffix('+').unwrap_or(&normalized);
    if matches!(
        base,
        "0BSD"
            | "APACHE-2.0"
            | "BSD-2-CLAUSE"
            | "BSD-3-CLAUSE"
            | "BSD-3-CLAUSE-CLEAR"
            | "BSL-1.0"
            | "ISC"
            | "MIT"
            | "MIT-0"
            | "MPL-2.0"
            | "PSF-2.0"
            | "PYTHON-2.0"
            | "UNICODE-3.0"
            | "UNLICENSE"
            | "ZLIB"
    ) {
        LicenseDecision::Allowed
    } else {
        LicenseDecision::Unknown
    }
}

fn least_restrictive(left: LicenseDecision, right: LicenseDecision) -> LicenseDecision {
    if left <= right {
        left
    } else {
        right
    }
}
