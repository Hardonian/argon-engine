// SPDX-License-Identifier: Apache-2.0
// Zero-dependency Ed25519 signed receipt contract (ready for ed25519-dalek verify_strict).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignatureFormatError {
    InvalidSignatureHexLength,
    NonHexCharacter,
    EmptyPayload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedReceipt<'a> {
    pub payload_b64: &'a str,
    pub signature_hex: &'a str,
}

impl<'a> SignedReceipt<'a> {
    /// Validates structural Ed25519 signature invariants (64 bytes = 128 hex chars) before crypto verify.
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
