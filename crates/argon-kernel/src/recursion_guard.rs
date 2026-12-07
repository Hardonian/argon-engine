// SPDX-License-Identifier: Apache-2.0
// Deterministic fail-closed recursion & capability guard (parity with Zeo Cedar policy).

/// Depth and token limits for a child authorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecursionBudget {
    /// Exclusive upper bound for spawning at the current depth.
    pub max_depth: u16,
    /// Current recursion depth.
    pub current_depth: u16,
    /// Tokens available before authorizing a child.
    pub remaining_tokens: u64,
}

/// Reasons child authorization is denied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardError {
    /// The current depth has reached the maximum.
    MaxDepthReached,
    /// No tokens remain or the requested spend exceeds the balance.
    BudgetExhausted,
    /// The requested capability is absent from the parent capability set.
    CapabilityDenied,
}

impl RecursionBudget {
    /// Verifies recursion bounds and capability subset before spawning a child node.
    ///
    /// # Errors
    /// Returns an error if depth, token budget, or parent capability constraints deny the child.
    pub fn authorize_child(
        &self,
        requested_cap: &str,
        parent_caps: &[&str],
        tokens_spent: u64,
    ) -> Result<Self, GuardError> {
        if self.current_depth >= self.max_depth {
            return Err(GuardError::MaxDepthReached);
        }
        if self.remaining_tokens == 0 || tokens_spent > self.remaining_tokens {
            return Err(GuardError::BudgetExhausted);
        }
        if !parent_caps.contains(&requested_cap) {
            return Err(GuardError::CapabilityDenied);
        }
        Ok(Self {
            max_depth: self.max_depth,
            current_depth: self.current_depth + 1,
            remaining_tokens: self.remaining_tokens - tokens_spent,
        })
    }
}
