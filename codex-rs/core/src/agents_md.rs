//! AGENTS.md discovery and user instruction assembly.
//!
//! Project-level documentation is primarily stored in files named `AGENTS.md`.
//! Additional fallback filenames can be configured via `project_doc_fallback_filenames`.
//! We include the concatenation of all files found along the path from the
//! project root to the current working directory as follows:
//!
//! 1.  Determine the project root by walking upwards from the current working
//!     directory until a configured `project_root_markers` entry is found.
//!     When `project_root_markers` is unset, the default marker list is used
//!     (`.git`). If no marker is found, only the current working directory is
//!     considered. An empty marker list disables parent traversal.
//! 2.  Collect every `AGENTS.md` found from the project root down to the
//!     current working directory (inclusive) and concatenate their contents in
//!     that order.
//! 3.  We do **not** walk past the project root.
//!
//! ## `@`-includes
//!
//! `@path/to/file.md` references in prose are inlined in place of the
//! `@`-token. References inside code blocks and inline code spans are ignored.
//! Includes resolve relative to the containing file, recurse up to 5 levels,
//! and count against `project_doc_max_bytes`. Circular references, missing
//! files, and references outside the project root are skipped with a warning.

use crate::config::Config;
use crate::context::UserInstructions as ContextUserInstructions;
use crate::environment_selection::TurnEnvironmentSnapshot;
use codex_config::ConfigLayerSource;
use codex_config::ConfigLayerStackOrdering;
use codex_config::default_project_root_markers;
use codex_config::merge_toml_values;
use codex_config::project_root_markers_from_config;
use codex_exec_server::ExecutorFileSystem;
use codex_extension_api::UserInstructions;
use codex_file_system::FindUpErrorPolicy;
use codex_file_system::find_nearest_ancestor_with_markers;
use codex_utils_absolute_path::AbsolutePathBuf;
use codex_utils_path_uri::PathUri;
use pulldown_cmark::Event;
use pulldown_cmark::Parser;
use pulldown_cmark::Tag;
use pulldown_cmark::TagEnd;
use regex::Regex;
use std::collections::HashSet;
use std::io;
use std::sync::LazyLock;
use toml::Value as TomlValue;
use tracing::error;

/// Default filename scanned for AGENTS.md instructions.
pub const DEFAULT_AGENTS_MD_FILENAME: &str = "AGENTS.md";
/// Preferred local override for AGENTS.md instructions.
pub const LOCAL_AGENTS_MD_FILENAME: &str = "AGENTS.override.md";

/// When both user and project AGENTS.md docs are present, they will be
/// concatenated with the following separator.
const AGENTS_MD_SEPARATOR: &str = "\n\n--- project-doc ---\n\n";

/// Maximum recursion depth for `@`-includes in project docs.
const MAX_INCLUDE_DEPTH: usize = 5;

/// Matches `@path` in prose. A non-word boundary before `@` rejects emails
/// while accepting punctuation like `(@path)`. The path must end with a
/// non-punctuation character so sentence-ending periods are not swallowed.
static AT_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|\W)@([a-zA-Z0-9_./-]*[a-zA-Z0-9_/-])").expect("AT_REF regex should compile")
});

/// Loads project AGENTS.md content and combines it with host-provided user
/// instructions.
pub(crate) async fn load_project_instructions(
    config: &Config,
    user_instructions: Option<UserInstructions>,
    environments: &TurnEnvironmentSnapshot,
) -> Option<LoadedAgentsMd> {
    let mut loaded = LoadedAgentsMd::from_user_instructions(user_instructions);
    for turn_environment in &environments.turn_environments {
        let filesystem = turn_environment.environment.get_filesystem();
        match read_agents_md(
            config,
            filesystem.as_ref(),
            &turn_environment.environment_id,
            turn_environment.cwd(),
        )
        .await
        {
            Ok(Some(docs)) => loaded.entries.extend(docs.entries),
            Ok(None) => {}
            Err(e) => {
                error!(
                    environment_id = turn_environment.environment_id,
                    "error trying to find AGENTS.md docs: {e:#}"
                );
            }
        }
    }

    (!loaded.is_empty()).then_some(loaded)
}

/// Attempt to locate and load AGENTS.md documentation.
///
/// On success returns `Ok(Some(loaded))` where `loaded` contains every
/// discovered doc. If no documentation file is found the function returns
/// `Ok(None)`. Unexpected I/O failures bubble up as `Err` so callers can
/// decide how to handle them.
async fn read_agents_md(
    config: &Config,
    fs: &dyn ExecutorFileSystem,
    environment_id: &str,
    cwd: &PathUri,
) -> io::Result<Option<LoadedAgentsMd>> {
    let max_total = config.project_doc_max_bytes;

    if max_total == 0 {
        return Ok(None);
    }

    let (project_root, paths) = agents_md_paths(config, cwd, fs).await?;
    if paths.is_empty() {
        return Ok(None);
    }

    let mut remaining: u64 = max_total as u64;
    let mut loaded = LoadedAgentsMd::default();

    for p in paths {
        if remaining == 0 {
            break;
        }

        let mut data = match fs.read_file(&p, /*sandbox*/ None).await {
            Ok(data) => data,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        let size = data.len() as u64;
        if size > remaining {
            data.truncate(remaining as usize);
        }

        if size > remaining {
            tracing::warn!(
                path = %p,
                remaining_bytes = remaining,
                "project doc exceeds remaining budget; truncating"
            );
        }

        let text = String::from_utf8_lossy(&data).to_string();
        if !text.trim().is_empty() {
            let include_budget = remaining.saturating_sub(data.len() as u64);
            let expanded =
                expand_includes_from_path(&text, &p, &project_root, include_budget, fs).await;
            remaining = remaining.saturating_sub(expanded.len() as u64);
            loaded.entries.push(InstructionEntry {
                contents: expanded,
                provenance: InstructionProvenance::Project {
                    source_path: p,
                    environment_id: environment_id.to_string(),
                    cwd: cwd.clone(),
                },
            });
        }
    }

    if loaded.is_empty() {
        Ok(None)
    } else {
        Ok(Some(loaded))
    }
}

/// Discovers AGENTS.md files from the project root to the current working
/// directory, inclusive. Symlinks are allowed.
async fn agents_md_paths(
    config: &Config,
    cwd: &PathUri,
    fs: &dyn ExecutorFileSystem,
) -> io::Result<(PathUri, Vec<PathUri>)> {
    let dir = cwd.clone();

    let mut merged = TomlValue::Table(toml::map::Map::new());
    for layer in config.config_layer_stack.get_layers(
        ConfigLayerStackOrdering::LowestPrecedenceFirst,
        /*include_disabled*/ false,
    ) {
        if matches!(layer.name, ConfigLayerSource::Project { .. }) {
            continue;
        }
        merge_toml_values(&mut merged, &layer.config);
    }
    let project_root_markers = match project_root_markers_from_config(&merged) {
        Ok(Some(markers)) => markers,
        Ok(None) => default_project_root_markers(),
        Err(err) => {
            tracing::warn!("invalid project_root_markers: {err}");
            default_project_root_markers()
        }
    };
    let project_root = find_nearest_ancestor_with_markers(
        fs,
        &dir,
        project_root_markers,
        FindUpErrorPolicy::Propagate,
        /*sandbox*/ None,
    )
    .await?;
    let (root, search_dirs) = if let Some(root) = project_root {
        let mut dirs = Vec::new();
        let mut cursor = dir.clone();
        loop {
            dirs.push(cursor.clone());
            if cursor == root {
                break;
            }
            let Some(parent) = cursor.parent() else {
                break;
            };
            cursor = parent;
        }
        dirs.reverse();
        (root, dirs)
    } else {
        (dir.clone(), vec![dir])
    };

    let mut found = Vec::new();
    let candidate_filenames = candidate_filenames(config);
    for directory in search_dirs {
        for name in &candidate_filenames {
            let candidate = directory
                .join(name)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
            match fs.get_metadata(&candidate, /*sandbox*/ None).await {
                Ok(metadata) if metadata.is_file => {
                    found.push(candidate);
                    break;
                }
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
    }
    Ok((root, found))
}

/// Collect `@`-references from prose text, skipping code blocks and inline
/// code spans. Returns `(byte_offset_of_@, path)` tuples so callers can replace
/// exact source ranges.
fn find_at_references(text: &str) -> Vec<(usize, String)> {
    let parser = Parser::new(text).into_offset_iter();
    let mut refs = Vec::new();
    let mut in_code_block = false;

    for (event, range) in parser {
        match event {
            Event::Start(Tag::CodeBlock(_)) => in_code_block = true,
            Event::End(TagEnd::CodeBlock) => in_code_block = false,
            Event::Code(_) => {}
            Event::Text(_) if !in_code_block => {
                let src = &text[range.start..range.end];
                for cap in AT_REF.captures_iter(src) {
                    let Some(path_match) = cap.get(1) else {
                        continue;
                    };
                    let at_offset = path_match.start() - 1;
                    refs.push((range.start + at_offset, path_match.as_str().to_string()));
                }
            }
            _ => {}
        }
    }

    refs
}

async fn expand_includes_from_path(
    text: &str,
    source_path: &PathUri,
    project_root: &PathUri,
    budget: u64,
    fs: &dyn ExecutorFileSystem,
) -> String {
    if find_at_references(text).is_empty() || budget == 0 {
        return text.to_string();
    }

    let root = fs
        .canonicalize(project_root, /*sandbox*/ None)
        .await
        .unwrap_or_else(|err| {
            tracing::warn!(
                path = %project_root,
                "could not canonicalize project root for @-include containment checks: {err}"
            );
            project_root.clone()
        });
    let mut processed = HashSet::new();
    if let Ok(canonical_source) = fs.canonicalize(source_path, /*sandbox*/ None).await {
        processed.insert(canonical_source);
    }
    let base_dir = source_path.parent().unwrap_or_else(|| source_path.clone());
    expand_includes(text, &base_dir, &root, budget, 0, &mut processed, fs).await
}

/// Replace `@path` references in `text` with the contents of the referenced
/// files. Recursion is capped at [`MAX_INCLUDE_DEPTH`]; included bytes count
/// against `budget`. All resolved paths must stay within `root`.
async fn expand_includes(
    text: &str,
    base_dir: &PathUri,
    root: &PathUri,
    budget: u64,
    depth: usize,
    processed: &mut HashSet<PathUri>,
    fs: &dyn ExecutorFileSystem,
) -> String {
    if depth >= MAX_INCLUDE_DEPTH || budget == 0 {
        return text.to_string();
    }

    let at_refs = find_at_references(text);
    if at_refs.is_empty() {
        return text.to_string();
    }

    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    let mut remaining = budget;

    for (at_start, rel_path) in &at_refs {
        if remaining == 0 {
            tracing::warn!(
                "@-include `{rel_path}` skipped: project_doc_max_bytes budget exhausted"
            );
            continue;
        }

        let target = match base_dir.join(rel_path) {
            Ok(target) => target,
            Err(err) => {
                tracing::warn!("@-include `{rel_path}` skipped: invalid path: {err}");
                continue;
            }
        };
        let canonical = match fs.canonicalize(&target, /*sandbox*/ None).await {
            Ok(canonical) => canonical,
            Err(err) => {
                tracing::warn!("@-include `{rel_path}` skipped: could not resolve path: {err}");
                continue;
            }
        };

        if !canonical.starts_with(root) {
            tracing::warn!("@-include `{rel_path}` skipped: resolves outside project root");
            continue;
        }

        if processed.contains(&canonical) {
            tracing::warn!("@-include `{rel_path}` skipped: circular reference detected");
            continue;
        }

        let metadata = match fs.get_metadata(&canonical, /*sandbox*/ None).await {
            Ok(metadata) => metadata,
            Err(err) => {
                tracing::warn!(
                    "@-include `{rel_path}` (resolved to `{canonical}`) could not be read: {err}"
                );
                continue;
            }
        };
        if !metadata.is_file {
            tracing::warn!("@-include `{rel_path}` skipped: target is not a file");
            continue;
        }
        if metadata.size > remaining {
            let size = metadata.size;
            tracing::warn!(
                "@-include `{rel_path}` skipped: file size ({size} bytes) exceeds remaining budget ({remaining} bytes)"
            );
            continue;
        }

        let bytes = match fs.read_file(&canonical, /*sandbox*/ None).await {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(
                    "@-include `{rel_path}` (resolved to `{canonical}`) could not be read: {err}"
                );
                continue;
            }
        };
        if bytes.len() as u64 > remaining {
            tracing::warn!(
                "@-include `{rel_path}` skipped: file size ({} bytes) exceeds remaining budget ({remaining} bytes)",
                bytes.len()
            );
            continue;
        }

        let content = String::from_utf8_lossy(&bytes).to_string();
        let child_dir = canonical.parent().unwrap_or_else(|| base_dir.clone());

        processed.insert(canonical.clone());
        let nested_budget = remaining.saturating_sub(content.len() as u64);
        let expanded = Box::pin(expand_includes(
            &content,
            &child_dir,
            root,
            nested_budget,
            depth + 1,
            processed,
            fs,
        ))
        .await;
        processed.remove(&canonical);

        remaining = remaining.saturating_sub(expanded.len() as u64);

        let token_len = 1 + rel_path.len();
        replacements.push((*at_start, token_len, expanded));
    }

    let mut result = text.to_string();
    replacements.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, len, expanded) in replacements {
        result.replace_range(start..start + len, &expanded);
    }

    result
}

fn candidate_filenames(config: &Config) -> Vec<&str> {
    let mut names: Vec<&str> = Vec::with_capacity(2 + config.project_doc_fallback_filenames.len());
    names.push(LOCAL_AGENTS_MD_FILENAME);
    names.push(DEFAULT_AGENTS_MD_FILENAME);
    for candidate in &config.project_doc_fallback_filenames {
        let candidate = candidate.as_str();
        if candidate.is_empty() {
            continue;
        }
        if !names.contains(&candidate) {
            names.push(candidate);
        }
    }
    names
}

/// Model-visible instructions loaded from AGENTS.md files and internal
/// guidance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadedAgentsMd {
    /// Host-provided user instructions.
    user_instructions: Option<UserInstructions>,

    /// Ordered instructions and their provenance.
    entries: Vec<InstructionEntry>,
}

impl LoadedAgentsMd {
    /// Creates loaded instructions containing one user-level AGENTS.md entry.
    pub fn new_user(contents: String, path: AbsolutePathBuf) -> Self {
        if contents.trim().is_empty() {
            return Self::default();
        }
        Self {
            user_instructions: Some(UserInstructions {
                text: contents,
                source: path,
            }),
            entries: Vec::new(),
        }
    }

    fn from_user_instructions(user_instructions: Option<UserInstructions>) -> Self {
        Self {
            user_instructions: user_instructions
                .filter(|instructions| !instructions.text.trim().is_empty()),
            entries: Vec::new(),
        }
    }

    /// Creates source-less user instructions for tests.
    ///
    /// This cannot be gated with `#[cfg(test)]` because integration tests
    /// compile `codex-core` as a normal dependency without that configuration.
    pub fn from_text_for_testing(contents: impl Into<String>) -> Self {
        let contents = contents.into();
        if contents.trim().is_empty() {
            return Self::default();
        }
        Self {
            user_instructions: None,
            entries: vec![InstructionEntry {
                contents,
                provenance: InstructionProvenance::Internal,
            }],
        }
    }

    fn is_empty(&self) -> bool {
        self.user_instructions.is_none()
            && self
                .entries
                .iter()
                .all(|entry| entry.contents.trim().is_empty())
    }

    /// Returns the concatenated model-visible instruction text.
    pub fn text(&self) -> String {
        if self.has_multiple_project_environments() {
            self.environment_labeled_text()
        } else {
            self.legacy_text()
        }
    }

    fn legacy_text(&self) -> String {
        let mut output = String::new();
        let mut has_previous = false;
        let mut previous_was_project = false;
        if let Some(instructions) = &self.user_instructions {
            output.push_str(&instructions.text);
            has_previous = true;
        }
        for entry in &self.entries {
            let is_project = matches!(&entry.provenance, InstructionProvenance::Project { .. });
            if has_previous {
                // The project-doc marker tells the model where workspace-scoped
                // instructions begin, so it is only needed on the transition
                // from user or internal instructions to project instructions.
                let separator = if is_project && !previous_was_project {
                    AGENTS_MD_SEPARATOR
                } else {
                    "\n\n"
                };
                output.push_str(separator);
            }
            output.push_str(&entry.contents);
            has_previous = true;
            previous_was_project = is_project;
        }
        output
    }

    fn environment_labeled_text(&self) -> String {
        let mut output = String::new();
        let mut has_previous = false;
        let mut previous_environment: Option<(&str, &PathUri)> = None;
        if let Some(instructions) = &self.user_instructions {
            output.push_str(&instructions.text);
            has_previous = true;
        }
        for entry in &self.entries {
            match &entry.provenance {
                InstructionProvenance::Project {
                    environment_id,
                    cwd,
                    ..
                } => {
                    if has_previous {
                        output.push_str("\n\n");
                    }
                    // One environment can contribute several hierarchical AGENTS.md files from
                    // its project root through its cwd. Label that environment once for the
                    // complete group rather than repeating the label before every file.
                    let environment = (environment_id.as_str(), cwd);
                    if previous_environment != Some(environment) {
                        output.push_str(&format!(
                            "for `{}` with root {}\n\n",
                            environment_id,
                            cwd.inferred_native_path_string()
                        ));
                    }
                    output.push_str(&entry.contents);
                    previous_environment = Some(environment);
                }
                InstructionProvenance::Internal => {
                    if has_previous {
                        output.push_str("\n\n");
                    }
                    output.push_str(&entry.contents);
                    previous_environment = None;
                }
            }
            has_previous = true;
        }
        output
    }

    pub(crate) fn contextual_user_fragment(&self) -> ContextUserInstructions {
        // One contributing project environment retains the legacy cwd wrapper. With two or more,
        // the body labels every contributing environment itself, so the outer cwd is omitted.
        let directory = if self.has_multiple_project_environments() {
            None
        } else {
            self.single_project_cwd()
                .map(PathUri::inferred_native_path_string)
        };
        ContextUserInstructions {
            directory,
            text: self.text(),
        }
    }

    /// Returns the AGENTS.md files that supplied instruction entries.
    pub fn sources(&self) -> impl Iterator<Item = PathUri> + '_ {
        self.user_instructions
            .iter()
            .map(|instructions| PathUri::from_abs_path(&instructions.source))
            .chain(
                self.entries
                    .iter()
                    .filter_map(|entry| entry.provenance.path()),
            )
    }

    fn has_multiple_project_environments(&self) -> bool {
        let mut first_environment_id = None;
        self.entries.iter().any(|entry| {
            let InstructionProvenance::Project { environment_id, .. } = &entry.provenance else {
                return false;
            };
            match first_environment_id {
                Some(first_environment_id) => first_environment_id != environment_id,
                None => {
                    first_environment_id = Some(environment_id);
                    false
                }
            }
        })
    }

    fn single_project_cwd(&self) -> Option<&PathUri> {
        self.entries
            .iter()
            .find_map(|entry| match &entry.provenance {
                InstructionProvenance::Project { cwd, .. } => Some(cwd),
                InstructionProvenance::Internal => None,
            })
    }
}

/// One model-visible instruction and its provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
struct InstructionEntry {
    /// Model-visible instruction text.
    contents: String,

    /// Origin of the instruction.
    provenance: InstructionProvenance,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum InstructionProvenance {
    /// Workspace instructions discovered from project AGENTS.md files.
    Project {
        /// Exact AGENTS.md file, distinct from the environment's selected cwd.
        source_path: PathUri,
        environment_id: String,
        cwd: PathUri,
    },

    /// Instructions without a file source, including internally defined guidance.
    Internal,
}

impl InstructionProvenance {
    fn path(&self) -> Option<PathUri> {
        match self {
            Self::Project { source_path, .. } => Some(source_path.clone()),
            Self::Internal => None,
        }
    }
}

#[cfg(test)]
#[path = "agents_md_tests.rs"]
mod tests;
