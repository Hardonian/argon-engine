// SPDX-License-Identifier: Apache-2.0
// Deterministic fail-closed recursion & capability guard (parity with Zeo Cedar policy).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecursionBudget {
    pub max_depth: u16,
    pub current_depth: u16,
    pub remaining_tokens: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardError {
    MaxDepthReached,
    BudgetExhausted,
    CapabilityDenied,
}

impl RecursionBudget {
    /// Verifies recursion bounds and capability subset before spawning a child node.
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
