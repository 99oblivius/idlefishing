//! Entry point: initializes tracing, preloads CUDA libraries, launches annotator UI.

use std::path::PathBuf;

mod annotator;
mod brain;
mod capture;
mod config;
mod controller;
mod input;
mod overlay;
mod runtime;
mod trainer;
mod vision;

// NOTE: plain fn main(), NOT #[tokio::main].
// GTK4 must own the main thread. Tokio runs on a spawned thread.
fn main() {
    tracing_subscriber::fmt()
        .with_target(false)
        .with_thread_ids(false)
        .with_level(true)
        .with_file(false)
        .with_line_number(false)
        .compact()
        .init();

    // Preload CUDA 12 libraries from .venv pip packages so ONNX Runtime's
    // CUDA EP can find them via dlopen. Needed when the system ships a newer
    // CUDA version (e.g. 13) than what ort was built against (12).
    {
        let venv_nvidia = PathBuf::from(".venv/lib");
        if venv_nvidia.exists() {
            let mut lib_dirs = Vec::new();
            let site_packages: Vec<_> = std::fs::read_dir(&venv_nvidia)
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("python"))
                .collect();
            for sp in site_packages {
                let nvidia_dir = sp.path().join("site-packages/nvidia");
                if nvidia_dir.is_dir() {
                    if let Ok(entries) = std::fs::read_dir(&nvidia_dir) {
                        for entry in entries.flatten() {
                            let lib_dir = entry.path().join("lib");
                            if lib_dir.is_dir() {
                                lib_dirs.push(lib_dir.canonicalize().unwrap_or(lib_dir));
                            }
                        }
                    }
                }
            }
            if !lib_dirs.is_empty() {
                // Update LD_LIBRARY_PATH and re-exec so the dynamic linker sees the libs
                let current = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
                let mut new_parts: Vec<String> = lib_dirs
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect();
                // Only re-exec if we haven't already (check if paths are already present)
                let already_set = !current.is_empty()
                    && new_parts.iter().all(|p| current.contains(p.as_str()));
                if !already_set {
                    if !current.is_empty() {
                        new_parts.push(current);
                    }
                    let new_ld_path = new_parts.join(":");
                    std::env::set_var("LD_LIBRARY_PATH", &new_ld_path);
                    // Re-exec ourselves so the dynamic linker picks up the new paths
                    // SAFETY: panic intentional at startup — cannot continue without own path
                    let exe = std::env::current_exe().expect("Failed to get current exe");
                    let args: Vec<String> = std::env::args().collect();
                    tracing::info!("Re-launching with venv NVIDIA CUDA libs in LD_LIBRARY_PATH");
                    use std::os::unix::process::CommandExt;
                    let err = std::process::Command::new(&exe)
                        .args(&args[1..])
                        .exec();
                    // .exec() only returns on error
                    tracing::error!("Failed to re-exec: {}", err);
                }
            }
        }
    }

    annotator::run_correct(PathBuf::from("training_data/"));
}
