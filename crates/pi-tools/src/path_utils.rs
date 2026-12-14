//! Path normalization shared by the execution tools.
//!
//! Port of `.upstream/packages/agent/src/harness/tools/path-utils.ts`.

use std::collections::HashSet;

use percent_encoding::percent_decode_str;
use pi_core::AbortSignal;
use unicode_normalization::UnicodeNormalization;
use url::Url;

use crate::error::FileResult;
use crate::types::ExecutionEnv;

const NARROW_NO_BREAK_SPACE: char = '\u{202F}';

/// Fold Unicode space variants for fallback lookups.
pub fn normalize_tool_path(path: &str) -> String {
    path.chars()
        .map(|c| match c {
            '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
            other => other,
        })
        .collect()
}

/// Resolve a literal path to an absolute path. The path need not exist.
pub async fn resolve_tool_path(
    env: &dyn ExecutionEnv,
    path: &str,
    abort: Option<AbortSignal>,
) -> FileResult<String> {
    env.absolute_path(path, abort).await
}

/// Resolve a path for reading by trying the written path before spelling variants.
pub async fn resolve_read_tool_path(
    env: &dyn ExecutionEnv,
    path: &str,
    abort: Option<AbortSignal>,
) -> FileResult<String> {
    let (_, absolute_path) = resolve_existing_tool_path(env, path, abort).await?;
    Ok(absolute_path)
}

/// Return the spelling found and its absolute location. Variants apply to the
/// supplied path before the environment attaches a working or home directory.
pub(crate) async fn resolve_existing_tool_path(
    env: &dyn ExecutionEnv,
    path: &str,
    abort: Option<AbortSignal>,
) -> FileResult<(String, String)> {
    let original = resolve_tool_path(env, path, abort.clone()).await?;
    let candidates = file_url_forms(path).unwrap_or_else(|| path_forms(path));
    let mut spellings = HashSet::from([path.to_owned()]);
    let variants: Vec<_> = candidates
        .into_iter()
        .filter(|name| spellings.insert(name.clone()))
        .collect();
    if variants.is_empty() || env.exists(&original, abort.clone()).await? {
        return Ok((path.to_owned(), original));
    }

    let mut tried = HashSet::from([original.clone()]);
    for spelling in variants {
        let absolute_path = resolve_tool_path(env, &spelling, abort.clone()).await?;
        if !tried.insert(absolute_path.clone()) {
            continue;
        }
        if env.exists(&absolute_path, abort.clone()).await? {
            return Ok((spelling, absolute_path));
        }
    }
    Ok((path.to_owned(), original))
}

fn path_forms(path: &str) -> Vec<String> {
    let folded = normalize_tool_path(path);
    [path, &folded]
        .into_iter()
        .flat_map(|spelling| {
            let decomposed: String = spelling.nfd().collect();
            let decomposed_with_curly_apostrophes = decomposed.replace('\'', "\u{2019}");
            [
                spelling.to_owned(),
                replace_meridiem_space(spelling),
                decomposed,
                spelling.replace('\'', "\u{2019}"),
                decomposed_with_curly_apostrophes,
            ]
        })
        .collect()
}

fn file_url_forms(path: &str) -> Option<Vec<String>> {
    if !path.starts_with("file://") {
        return None;
    }
    let url = Url::parse(path).ok()?;
    let names: Vec<_> = url
        .path_segments()?
        .map(|name| {
            percent_decode_str(name)
                .decode_utf8()
                .ok()
                .map(|decoded| path_forms(&decoded))
        })
        .collect::<Option<_>>()?;
    let mut forms = Vec::new();
    for form in 1..names.first()?.len() {
        if names.iter().all(|name| name[form] == name[0]) {
            continue;
        }
        let mut variant = url.clone();
        variant
            .path_segments_mut()
            .ok()?
            .clear()
            .extend(names.iter().map(|name| &name[form]));
        forms.push(variant.into());
    }
    Some(forms)
}

/// ` AM.` / ` PM.` (any case) becomes narrow-no-break-space + AM/PM, matching
/// upstream's `/ (AM|PM)\./gi` replacement.
fn replace_meridiem_space(path: &str) -> String {
    let bytes: Vec<char> = path.chars().collect();
    let mut out = String::with_capacity(path.len());
    let mut i = 0;
    while i < bytes.len() {
        let is_meridiem = bytes[i] == ' '
            && i + 3 < bytes.len()
            && bytes[i + 3] == '.'
            && matches!(bytes[i + 1], 'A' | 'a' | 'P' | 'p')
            && matches!(bytes[i + 2], 'M' | 'm');
        if is_meridiem {
            out.push(NARROW_NO_BREAK_SPACE);
            out.push(bytes[i + 1]);
            out.push(bytes[i + 2]);
            out.push('.');
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::memory::MemoryExecutionEnv;

    #[test]
    fn preserves_a_leading_at_character_in_a_path() {
        assert_eq!(
            normalize_tool_path("@types/global.d.ts"),
            "@types/global.d.ts"
        );
        assert_eq!(normalize_tool_path("@~draft.md"), "@~draft.md");
        assert_eq!(normalize_tool_path("src/main.rs"), "src/main.rs");
    }

    #[test]
    fn folds_unicode_spaces() {
        assert_eq!(normalize_tool_path("a\u{00A0}b"), "a b");
        assert_eq!(normalize_tool_path("a\u{2009}b"), "a b");
        assert_eq!(normalize_tool_path("a\u{3000}b"), "a b");
        // U+202F is folded here even though the read variants add it back.
        assert_eq!(normalize_tool_path("a\u{202F}b"), "a b");
    }

    #[test]
    fn rewrites_the_meridiem_space() {
        assert_eq!(
            replace_meridiem_space("Screenshot at 9.41.00 AM.png"),
            "Screenshot at 9.41.00\u{202F}AM.png"
        );
        assert_eq!(replace_meridiem_space("shot pm.png"), "shot\u{202F}pm.png");
        assert_eq!(replace_meridiem_space("plain name.png"), "plain name.png");
    }

    #[tokio::test]
    async fn resolves_relative_paths_against_the_cwd() {
        let env = Arc::new(MemoryExecutionEnv::new("/work"));
        let resolved = resolve_tool_path(env.as_ref(), "@types/global.d.ts", None)
            .await
            .unwrap();
        assert_eq!(resolved, "/work/@types/global.d.ts");
    }

    #[tokio::test]
    async fn read_resolution_prefers_an_existing_variant() {
        let env = Arc::new(MemoryExecutionEnv::new("/work"));
        env.write_text("/work/it\u{2019}s.txt", "hi").await;

        let resolved = resolve_read_tool_path(env.as_ref(), "it's.txt", None)
            .await
            .unwrap();
        assert_eq!(resolved, "/work/it\u{2019}s.txt");
    }

    #[tokio::test]
    async fn literal_unicode_spaces_take_precedence_and_writes_keep_them() {
        let env = MemoryExecutionEnv::new("/work");
        env.write_text("/work/a b.txt", "plain").await;
        let literal = "/work/a\u{00A0}b.txt";
        assert_eq!(
            resolve_tool_path(&env, "a\u{00A0}b.txt", None)
                .await
                .unwrap(),
            literal
        );
        assert_eq!(
            resolve_read_tool_path(&env, "a\u{00A0}b.txt", None)
                .await
                .unwrap(),
            "/work/a b.txt"
        );
        env.write_text(literal, "literal").await;
        assert_eq!(
            resolve_read_tool_path(&env, "a\u{00A0}b.txt", None)
                .await
                .unwrap(),
            literal
        );
    }

    #[test]
    fn file_url_fallbacks_preserve_escaped_filename_characters() {
        let forms = file_url_forms("file:///work/a%25%23%3F%27%C2%A0b.txt").unwrap();
        assert!(forms
            .iter()
            .any(|form| form == "file:///work/a%25%23%3F%E2%80%99%20b.txt"));
    }

    #[tokio::test]
    async fn read_resolution_falls_back_to_the_plain_path() {
        let env = Arc::new(MemoryExecutionEnv::new("/work"));
        let resolved = resolve_read_tool_path(env.as_ref(), "missing.txt", None)
            .await
            .unwrap();
        assert_eq!(resolved, "/work/missing.txt");
    }
}
