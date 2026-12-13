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

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Mark {
    /// Marked as a favourite or as interesting.
    #[serde(default)]
    pub star: bool,
    #[serde(default)]
    pub note: String,
}

impl Mark {
    fn is_empty(&self) -> bool {
        !self.star && self.note.trim().is_empty()
    }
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
        ensure!(
            !id.is_empty() && id.chars().count() <= MAX_ID_CHARS,
            "invalid entry id"
        );
        ensure!(
            mark.note.chars().count() <= MAX_NOTE_CHARS,
            "notes are limited to {MAX_NOTE_CHARS} characters"
        );
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut marks = self.all();
        if mark.is_empty() {
            marks.remove(id);
        } else {
            marks.insert(id.to_owned(), mark);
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
