//! Saved experiments: `<checkpoints>/experiments/<id>/` holds `origin.flf`, the original world at
//! the fork with its own config, and `experiment.json`, the resolved intervention and the view.
//! Opening one forks the checkpoint again with the same intervention, which reproduces the
//! experiment on compatible hardware and shaders.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sim_core::butterfly::InterventionRecord;
use sim_core::config::{CameraState, RenderConfig, SimConfig};

use crate::protocol::{ExperimentListEntry, ForkView, sanitize_name};

const DIR: &str = "experiments";
const ORIGIN: &str = "origin.flf";
const FILE: &str = "experiment.json";
const VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentFile {
    pub version: u32,
    pub preset_name: String,
    pub seed: u64,
    pub fork_tick: u32,
    pub description: String,
    pub record: InterventionRecord,
    /// The config both worlds ran with: the original's. Files saved before the altered world
    /// followed the original's food supply have it frozen here; loading uses `origin.flf`.
    pub config: SimConfig,
    /// Ticks the experiment had run when it was saved.
    pub elapsed: u32,
    pub camera: CameraState,
    pub render_style: RenderConfig,
    pub view: ForkView,
    pub gpu: String,
    pub compute_shader_hash: String,
    pub render_shader_hash: String,
    pub saved_unix_ms: u64,
}

fn root(checkpoints: &Path) -> PathBuf {
    checkpoints.join(DIR)
}

fn folder(checkpoints: &Path, id: &str) -> Result<PathBuf> {
    ensure!(
        !id.is_empty() && sanitize_name(id) == id,
        "'{id}' is not an experiment name"
    );
    Ok(root(checkpoints).join(id))
}

/// Writes a new experiment folder. `write_origin` writes the fork-point checkpoint.
pub fn save(
    checkpoints: &Path,
    name: Option<&str>,
    mut file: ExperimentFile,
    write_origin: impl FnOnce(&Path) -> Result<()>,
) -> Result<String> {
    let base = name
        .map(sanitize_name)
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| format!("{}_s{}_t{:06}", sanitize_name(&file.preset_name), file.seed, file.fork_tick));
    std::fs::create_dir_all(root(checkpoints))?;
    let (id, dir) = (1..)
        .map(|n| if n == 1 { base.clone() } else { format!("{base}_{n}") })
        .map(|id| {
            let dir = root(checkpoints).join(&id);
            (id, dir)
        })
        .find(|(_, dir)| !dir.exists())
        .expect("some number is free");
    // Written next to its final place, so a half-written experiment is never listed.
    let tmp = root(checkpoints).join(format!(".tmp-{id}"));
    std::fs::create_dir_all(&tmp)?;
    let result = (|| {
        write_origin(&tmp.join(ORIGIN))?;
        file.version = VERSION;
        file.saved_unix_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        std::fs::write(tmp.join(FILE), serde_json::to_vec_pretty(&file)?)?;
        std::fs::rename(&tmp, &dir).with_context(|| format!("saving {dir:?}"))
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&tmp);
    }
    result.map(|()| id)
}

/// The fork-point checkpoint and the description of a saved experiment.
pub fn open(checkpoints: &Path, id: &str) -> Result<(PathBuf, ExperimentFile)> {
    let dir = folder(checkpoints, id)?;
    let text = std::fs::read(dir.join(FILE)).with_context(|| format!("no experiment '{id}'"))?;
    let file: ExperimentFile = serde_json::from_slice(&text).context("unreadable experiment.json")?;
    ensure!(file.version <= VERSION, "experiment '{id}' needs a newer server");
    Ok((dir.join(ORIGIN), file))
}

pub fn list(checkpoints: &Path) -> Vec<ExperimentListEntry> {
    let mut entries: Vec<_> = std::fs::read_dir(root(checkpoints))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let id = entry.file_name().into_string().ok().filter(|n| !n.starts_with('.'))?;
            let (_, file) = open(checkpoints, &id).ok()?;
            Some(ExperimentListEntry {
                id,
                preset_name: file.preset_name,
                fork_tick: file.fork_tick,
                elapsed: file.elapsed,
                description: file.description,
                saved_unix_ms: file.saved_unix_ms,
            })
        })
        .collect();
    entries.sort_by(|a, b| b.saved_unix_ms.cmp(&a.saved_unix_ms));
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_core::butterfly::{Change, Intervention};

    #[test]
    fn saved_experiments_list_and_reopen_and_names_stay_inside() {
        let dir = std::env::temp_dir().join(format!("flutterfly-experiments-{}", std::process::id()));
        let record = InterventionRecord {
            tick: 7,
            slot: 3,
            cell_id: 9,
            position: [1.0, 2.0],
            action: Intervention::Rotate { degrees: 1.0 },
            change: Change::Rotated { from: [1.0, 0.0], to: [0.9998, 0.0175] },
        };
        let file = ExperimentFile {
            version: 0,
            preset_name: "search".into(),
            seed: 1,
            fork_tick: 7,
            description: record.describe(),
            record,
            config: SimConfig::search_default(),
            elapsed: 100,
            camera: CameraState::centered(512),
            render_style: RenderConfig::default(),
            view: ForkView::Both,
            gpu: "test".into(),
            compute_shader_hash: String::new(),
            render_shader_hash: String::new(),
            saved_unix_ms: 0,
        };
        let write = |path: &Path| {
            std::fs::write(path, "x")?;
            Ok(())
        };
        let a = save(&dir, Some("my run!"), file.clone(), write).unwrap();
        let b = save(&dir, Some("my run!"), file.clone(), write).unwrap();
        assert_eq!((a.as_str(), b.as_str()), ("my_run_", "my_run__2"));
        assert!(save(&dir, None, file, |_| anyhow::bail!("disk full")).is_err());
        let listed = list(&dir);
        assert_eq!(listed.len(), 2);
        let (origin, opened) = open(&dir, &a).unwrap();
        assert!(origin.exists());
        assert_eq!(opened.record, record);
        for bad in ["../x", "a/b", "", ".tmp-x"] {
            assert!(open(&dir, bad).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
