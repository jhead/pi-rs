//! Port of `packages/ai/src/utils/oauth-page.ts`.
//!
//! The SDK serves these pages through the opt-in
//! [`loopback callback server`](crate::LoginContext::with_local_callback_server).
//! Hosts can render the same page for callbacks they handle themselves.

use serde::{Deserialize, Serialize};

const LOGO_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800" aria-hidden="true"><path fill="currentColor" fill-rule="evenodd" d="M165.29 165.29 H517.36 V400 H400 V517.36 H282.65 V634.72 H165.29 Z M282.65 282.65 V400 H400 V282.65 Z"/><path fill="currentColor" d="M517.36 400 H634.72 V634.72 H517.36 Z"/></svg>"##;

/// The landing page's exact inline stylesheet. Hosts can allow its hash in
/// their Content-Security-Policy.
pub const OAUTH_PAGE_STYLE: &str = r#"
    :root {
      --text: #18181b;
      --text-dim: #52525b;
      --page-bg: #fafafa;
      --font-sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans", sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji";
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --text: #fafafa;
        --text-dim: #a1a1aa;
        --page-bg: #09090b;
      }
    }
    * { box-sizing: border-box; }
    html { color-scheme: light dark; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background: var(--page-bg);
      color: var(--text);
      font-family: var(--font-sans);
      text-align: center;
    }
    main {
      width: 100%;
      max-width: 560px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }
    .logo {
      width: 72px;
      height: 72px;
      display: block;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 28px;
      line-height: 1.15;
      font-weight: 650;
      color: var(--text);
    }
    p {
      margin: 0;
      line-height: 1.7;
      color: var(--text-dim);
      font-size: 15px;
    }
    .details {
      margin-top: 16px;
      font-family: var(--font-mono);
      font-size: 13px;
      color: var(--text-dim);
      white-space: pre-wrap;
      word-break: break-word;
    }
  "#;

/// Text displayed on an OAuth landing page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthPageOptions {
    pub title: String,
    pub heading: String,
    pub message: String,
    /// Optional detail displayed in a monospace font.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

/// Render a themed OAuth landing page. All supplied text is HTML-escaped.
pub fn oauth_page_html(options: OAuthPageOptions) -> String {
    render_page(
        &options.title,
        &options.heading,
        &options.message,
        options.details.as_deref(),
    )
}

fn escape_html(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            _ => escaped.push(c),
        }
    }
    escaped
}

fn render_page(title: &str, heading: &str, message: &str, details: Option<&str>) -> String {
    let title = escape_html(title);
    let heading = escape_html(heading);
    let message = escape_html(message);
    let details = details
        .map(|d| format!("<div class=\"details\">{}</div>", escape_html(d)))
        .unwrap_or_default();

    format!(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  <title>{title}</title>
  <style>{OAUTH_PAGE_STYLE}</style>
</head>
<body>
  <main>
    <div class="logo">{LOGO_SVG}</div>
    <h1>{heading}</h1>
    <p>{message}</p>
    {details}
  </main>
</body>
</html>"#
    )
}

pub fn oauth_success_html(message: &str) -> String {
    render_page(
        "Authentication successful",
        "Authentication successful",
        message,
        None,
    )
}

pub fn oauth_error_html(message: &str, details: Option<&str>) -> String {
    render_page(
        "Authentication failed",
        "Authentication failed",
        message,
        details,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_supplied_details_are_escaped() {
        let page = oauth_error_html("Denied", Some("<script>alert(1)</script>"));
        assert!(!page.contains("<script>alert"));
        assert!(page.contains("&lt;script&gt;"));
    }

    #[test]
    fn custom_page_escapes_text_and_exposes_its_exact_stylesheet() {
        let page = oauth_page_html(OAuthPageOptions {
            title: "Pi & sign-in".into(),
            heading: "<Done>".into(),
            message: "\"Close\" this page.".into(),
            details: Some("You're signed in.".into()),
        });

        assert!(page.contains("<title>Pi &amp; sign-in</title>"));
        assert!(page.contains("<h1>&lt;Done&gt;</h1>"));
        assert!(page.contains("<p>&quot;Close&quot; this page.</p>"));
        assert!(page.contains("You&#39;re signed in."));
        assert!(page.contains(r#"<meta name="color-scheme" content="light dark" />"#));
        assert!(page.contains(&format!("<style>{OAUTH_PAGE_STYLE}</style>")));
        assert_eq!(page.matches("<style>").count(), 1);
    }

    #[test]
    fn success_page_carries_the_message() {
        let page = oauth_success_html("You can close this window.");
        assert!(page.contains("Authentication successful"));
        assert!(page.contains("You can close this window."));
    }
}
