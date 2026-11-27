// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `set_plugin_path` keeps the first path it is given, so a later call cannot
//! silently switch the process to another PJRT plugin.

use rlx_tpu::set_plugin_path;

#[test]
fn plugin_path_is_pinned_once() {
    let first = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("no-plugin-here");
    let second = first.with_extension("other");
    assert_eq!(set_plugin_path(&first), Ok(()));
    assert_eq!(set_plugin_path(&second), Err(first));
}
