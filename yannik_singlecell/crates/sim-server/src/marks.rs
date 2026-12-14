//! Favourites and notes the dashboard keeps on archive entries: `marks.json` in the archive directory.
//!
//! The evaluator never reads or writes this file, so it survives the archive being rewritten. Marks of
//! entries that later leave the archive are kept, in case they come back.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

const MARKS_FILE: &str = "marks.json";
const MAX_NOTE_CHARS: usize = 20_000;
const MAX_ID_CHARS: usize = 200;
/// Same limit as the evaluator's `--tags`.
pub const MAX_TAG_CHARS: usize = 40;
const MAX_TAGS: usize = 64;
/// Entries one batch may change, e.g. tagging everything the atlas shows.
const MAX_BATCH: usize = 10_000;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Mark {
    /// Marked as a favourite or as interesting.
    #[serde(default)]
    pub star: bool,
    #[serde(default)]
    pub note: String,
    /// The entry's tags. None until they are edited: until then the dashboard shows the tags of
    /// the sweep that made the entry (`run_tags` in `archive.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
}

impl Mark {
    fn is_empty(&self) -> bool {
        !self.star && self.note.trim().is_empty() && self.tags.is_none()
    }

    fn validate(&mut self) -> Result<()> {
        ensure!(
            self.note.chars().count() <= MAX_NOTE_CHARS,
            "notes are limited to {MAX_NOTE_CHARS} characters"
        );
        if let Some(tags) = &mut self.tags {
            *tags = clean_tags(tags)?;
        }
        Ok(())
    }
}

/// Trimmed tags with inner whitespace collapsed, without repeats; refuses empty, long or comma tags.
pub fn clean_tags(tags: &[String]) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    for tag in tags {
        let tag = tag.split_whitespace().collect::<Vec<_>>().join(" ");
        ensure!(!tag.is_empty(), "tags must not be empty");
        ensure!(!tag.contains(','), "tags must not contain commas: {tag:?}");
        ensure!(
            tag.chars().count() <= MAX_TAG_CHARS,
            "tags are limited to {MAX_TAG_CHARS} characters: {tag:?}"
        );
        if !out.contains(&tag) {
            out.push(tag);
        }
    }
    ensure!(out.len() <= MAX_TAGS, "at most {MAX_TAGS} tags per entry");
    Ok(out)
}

pub type Marks = BTreeMap<String, Mark>;

pub struct MarksStore {
    path: PathBuf,
    /// Serialises read-modify-write, so two quick edits never lose one another.
    lock: Mutex<()>,
}

impl MarksStore {
    pub fn new(archive_dir: PathBuf) -> Self {
        Self {
            path: archive_dir.join(MARKS_FILE),
            lock: Mutex::new(()),
        }
    }

    /// Every mark; empty when the file is missing or unreadable.
    pub fn all(&self) -> Marks {
        std::fs::read(&self.path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    /// Sets one entry's mark (an empty one removes it) and returns every mark.
    pub fn set(&self, id: &str, mark: Mark) -> Result<Marks> {
        self.set_many(BTreeMap::from([(id.to_owned(), mark)]))
    }

    /// Sets several entries' marks at once, all or none.
    pub fn set_many(&self, changes: Marks) -> Result<Marks> {
        ensure!(changes.len() <= MAX_BATCH, "at most {MAX_BATCH} entries at once");
        let mut changes = changes;
        for (id, mark) in &mut changes {
            ensure!(
                !id.is_empty() && id.chars().count() <= MAX_ID_CHARS,
                "invalid entry id"
            );
            mark.validate()?;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut marks = self.all();
        for (id, mark) in changes {
            if mark.is_empty() {
                marks.remove(&id);
            } else {
                marks.insert(id, mark);
            }
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let partial = self.path.with_file_name(format!(".{MARKS_FILE}.tmp"));
        std::fs::write(&partial, serde_json::to_vec_pretty(&marks)?)?;
        std::fs::rename(&partial, &self.path).with_context(|| format!("writing {:?}", self.path))?;
        Ok(marks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str) -> MarksStore {
        let dir = std::env::temp_dir().join(format!("flutterfly-marks-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        MarksStore::new(dir)
    }

    #[test]
    fn tags_are_cleaned_and_kept_when_emptied() {
        let store = store("tags");
        let tags = |t: &[&str]| Some(t.iter().map(|s| s.to_string()).collect());
        let all = store
            .set("exp-1", Mark { tags: tags(&[" food ", "2m   test", "food"]), ..Mark::default() })
            .unwrap();
        assert_eq!(all["exp-1"].tags, tags(&["food", "2m test"]));
        // Cleared tags stay recorded, or the sweep's tags would show again.
        let all = store.set("exp-1", Mark { tags: tags(&[]), ..Mark::default() }).unwrap();
        assert_eq!(all["exp-1"].tags, tags(&[]));
        assert!(store.set("exp-1", Mark { tags: tags(&["a,b"]), ..Mark::default() }).is_err());
        let all = store.set("exp-1", Mark::default()).unwrap();
        assert!(all.is_empty());
    }

    #[test]
    fn marks_without_tags_still_load() {
        let store = store("old");
        std::fs::create_dir_all(store.path.parent().unwrap()).unwrap();
        std::fs::write(&store.path, r#"{"exp-1":{"star":true,"note":""}}"#).unwrap();
        assert_eq!(store.all()["exp-1"], Mark { star: true, ..Mark::default() });
    }
}
