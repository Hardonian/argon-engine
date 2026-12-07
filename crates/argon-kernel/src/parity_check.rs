// SPDX-License-Identifier: Apache-2.0
// Validates Zeo-emitted Ed25519 + in-toto parity fixtures (32B pubkey, 64B sig, 32B SHA-256).

/// Malformed parity wire fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityError {
    /// The public key is not 64 hexadecimal characters.
    InvalidPublicKeyHex,
    /// The signature is not 128 hexadecimal characters.
    InvalidSignatureHex,
    /// The digest is not 64 hexadecimal characters.
    InvalidDigestHex,
    /// The payload is empty.
    EmptyPayload,
}

/// Borrowed parity wire data; structural checks do not verify signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeoParityWire<'a> {
    /// Ed25519 public key in hexadecimal.
    pub raw_pubkey_hex: &'a str,
    /// Ed25519 signature in hexadecimal.
    pub signature_hex: &'a str,
    /// Canonical payload digest in hexadecimal.
    pub canonical_sha256: &'a str,
    /// Base64-encoded payload; encoding is not validated here.
    pub payload_b64: &'a str,
}

fn is_valid_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

impl ZeoParityWire<'_> {
    /// Checks key, signature, digest lengths and payload presence without cryptographic verification.
    ///
    /// # Errors
    /// Returns an error for malformed hexadecimal fields or an empty payload.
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
