// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A pinned plugin replaces the environment search instead of extending it.
//! This is its own test binary because the pin is process-wide.

use rlx_tpu::set_plugin_path;

/// Needs a real plugin in `LIBTPU_PATH`; without one there is nothing to
/// compare the pin against.
#[test]
fn a_pinned_plugin_replaces_the_env_search() {
    if std::env::var_os("LIBTPU_PATH").is_none() {
        return;
    }
    let missing = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("no-plugin-here.so");
    assert_eq!(set_plugin_path(&missing), Ok(()));
    assert!(
        !rlx_tpu::is_available(),
        "a pinned plugin that cannot be loaded must not fall back to LIBTPU_PATH"
    );
}
