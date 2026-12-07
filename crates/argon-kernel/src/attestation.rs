// SPDX-License-Identifier: Apache-2.0
// Zero-dependency in-toto Statement v1 envelope validator for cross-runtime Zeo parity.

/// Structural attestation validation failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttestationError {
    /// The statement type is not in-toto Statement v1.
    InvalidStatementType,
    /// The digest is not 64 ASCII hexadecimal characters.
    InvalidDigestLength,
    /// The subject name is empty.
    EmptySubject,
}

/// Borrowed in-toto statement metadata; validation is structural, not cryptographic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttestationEnvelope<'a> {
    /// Statement specification URI.
    pub statement_type: &'a str,
    /// Name of the attested subject.
    pub subject_name: &'a str,
    /// SHA-256 digest encoded as hexadecimal.
    pub sha256_hex: &'a str,
    /// Reported token consumption.
    pub tokens_used: u64,
}

impl AttestationEnvelope<'_> {
    /// Supported in-toto statement specification URI.
    pub const EXPECTED_TYPE: &'static str = "https://in-toto.io/Statement/v1";

    /// Checks statement type, subject presence, and digest format.
    ///
    /// # Errors
    /// Returns an error for an unsupported statement type, empty subject, or malformed digest.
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
