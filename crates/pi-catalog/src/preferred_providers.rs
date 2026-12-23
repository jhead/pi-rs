//! Provider display order from `packages/ai/src/providers/preferred.ts`.

use crate::providers::Provider;

/// Preferred provider IDs in display order.
pub const PREFERRED_PROVIDER_IDS: &[&str] = &["radius", "openrouter"];

/// Whether a provider receives display priority.
pub fn is_preferred_provider(provider_id: &str) -> bool {
    PREFERRED_PROVIDER_IDS.contains(&provider_id)
}

/// Sort a caller's providers without reading the built-in catalog.
///
/// Rust uses a locale-independent comparison of lowercased names.
pub fn sort_providers_for_display(mut providers: Vec<Provider>) -> Vec<Provider> {
    providers.sort_by_cached_key(|provider| {
        let rank = PREFERRED_PROVIDER_IDS
            .iter()
            .position(|&id| id == provider.id.as_str())
            .unwrap_or(PREFERRED_PROVIDER_IDS.len());
        (rank, provider.name.to_lowercase())
    });
    providers
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_core::Api;

    #[test]
    fn preferred_providers_come_first_then_the_rest_by_name() {
        let providers = [
            ("zai", "Z.AI"),
            ("openrouter", "OpenRouter"),
            ("a-google", "Google"),
            ("radius", "Radius"),
            ("z-anthropic", "Anthropic"),
        ]
        .into_iter()
        .map(|(id, name)| {
            let mut provider = Provider::new(id, Api::OpenAiCompletions);
            provider.name = name.into();
            provider
        })
        .collect();
        let sorted = sort_providers_for_display(providers);
        let ids: Vec<_> = sorted.iter().map(|provider| provider.id.as_str()).collect();

        assert_eq!(PREFERRED_PROVIDER_IDS, ["radius", "openrouter"]);
        assert_eq!(
            ids,
            ["radius", "openrouter", "z-anthropic", "a-google", "zai"]
        );
    }

    #[test]
    fn only_the_preferred_providers_receive_priority() {
        assert!(is_preferred_provider("radius"));
        assert!(is_preferred_provider("openrouter"));
        assert!(!is_preferred_provider("anthropic"));
    }
}
