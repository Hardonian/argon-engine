// SPDX-License-Identifier: Apache-2.0
// Zero-dependency in-toto Statement v1 envelope validator for cross-runtime Zeo parity.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttestationError {
    InvalidStatementType,
    InvalidDigestLength,
    EmptySubject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttestationEnvelope<'a> {
    pub statement_type: &'a str,
    pub subject_name: &'a str,
    pub sha256_hex: &'a str,
    pub tokens_used: u64,
}

impl<'a> AttestationEnvelope<'a> {
    pub const EXPECTED_TYPE: &'static str = "https://in-toto.io/Statement/v1";

    pub fn validate(&self) -> Result<(), AttestationError> {
        if self.statement_type != Self::EXPECTED_TYPE {
            return Err(AttestationError::InvalidStatementType);
        }
        if self.subject_name.is_empty() {
            return Err(AttestationError::EmptySubject);
        }
        if self.sha256_hex.len() != 64 || !self.sha256_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(AttestationError::InvalidDigestLength);
        }
        Ok(())
    }
}
