// SPDX-License-Identifier: Apache-2.0
// Validates Zeo-emitted Ed25519 + in-toto parity fixtures (32B pubkey, 64B sig, 32B SHA-256).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityError {
    InvalidPublicKeyHex,
    InvalidSignatureHex,
    InvalidDigestHex,
    EmptyPayload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeoParityWire<'a> {
    pub raw_pubkey_hex: &'a str,
    pub signature_hex: &'a str,
    pub canonical_sha256: &'a str,
    pub payload_b64: &'a str,
}

fn is_valid_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

impl<'a> ZeoParityWire<'a> {
    pub fn verify_wire_invariants(&self) -> Result<(), ParityError> {
        if !is_valid_hex(self.raw_pubkey_hex, 64) {
            return Err(ParityError::InvalidPublicKeyHex);
        }
        if !is_valid_hex(self.signature_hex, 128) {
            return Err(ParityError::InvalidSignatureHex);
        }
        if !is_valid_hex(self.canonical_sha256, 64) {
            return Err(ParityError::InvalidDigestHex);
        }
        if self.payload_b64.is_empty() {
            return Err(ParityError::EmptyPayload);
        }
        Ok(())
    }
}
