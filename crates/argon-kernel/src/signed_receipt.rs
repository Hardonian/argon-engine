// SPDX-License-Identifier: Apache-2.0
// Zero-dependency Ed25519 signed receipt contract (ready for ed25519-dalek verify_strict).

/// Structural signed receipt validation failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignatureFormatError {
    /// The signature does not contain 128 characters.
    InvalidSignatureHexLength,
    /// The signature contains a non-hexadecimal character.
    NonHexCharacter,
    /// The payload is empty.
    EmptyPayload,
}

/// Borrowed receipt payload and signature; no cryptographic verification is performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedReceipt<'a> {
    /// Base64-encoded payload; encoding is not validated here.
    pub payload_b64: &'a str,
    /// Ed25519 signature in hexadecimal.
    pub signature_hex: &'a str,
}

impl SignedReceipt<'_> {
    /// Validates structural Ed25519 signature invariants (64 bytes = 128 hex chars) before crypto verify.
    ///
    /// # Errors
    /// Returns an error for an empty payload or a signature with incorrect length or non-hex characters.
    pub fn validate_format(&self) -> Result<(), SignatureFormatError> {
        if self.payload_b64.is_empty() {
            return Err(SignatureFormatError::EmptyPayload);
        }
        if self.signature_hex.len() != 128 {
            return Err(SignatureFormatError::InvalidSignatureHexLength);
        }
        if !self.signature_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SignatureFormatError::NonHexCharacter);
        }
        Ok(())
    }
}
