//! Mouse button event injection into a target window via xdotool.

use anyhow::{Context, Result};

/// Client for injecting mouse button events into a target game window.
pub struct InputClient {
    window_id: String,
    is_pressed: bool,
}

impl InputClient {
    pub fn new(title_substr: &str) -> Result<Self> {
        let window_id = find_window_id(title_substr)?;
        tracing::info!("InputClient targeting window {} (\"{}\")", window_id, title_substr);
        Ok(Self { window_id, is_pressed: false })
    }

    pub fn press(&mut self) -> Result<()> {
        if self.is_pressed { return Ok(()); }
        tracing::info!(window = %self.window_id, "xdotool mousedown");
        self.xdotool(&["mousedown", "--window", &self.window_id, "1"])?;
        self.is_pressed = true;
        Ok(())
    }

    pub fn release(&mut self) -> Result<()> {
        if !self.is_pressed { return Ok(()); }
        tracing::info!(window = %self.window_id, "xdotool mouseup");
        self.xdotool(&["mouseup", "--window", &self.window_id, "1"])?;
        self.is_pressed = false;
        Ok(())
    }

    /// Atomic click: press, hold 50ms, release.
    /// Used for cast/hook/collect where the game needs a real click.
    pub fn click(&mut self) -> Result<()> {
        self.press()?;
        std::thread::sleep(std::time::Duration::from_millis(50));
        self.release()?;
        Ok(())
    }

    pub fn is_pressed(&self) -> bool {
        self.is_pressed
    }

    fn xdotool(&self, args: &[&str]) -> Result<()> {
        let status = std::process::Command::new("xdotool")
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .context("Failed to run xdotool")?;
        if !status.success() {
            anyhow::bail!("xdotool exited with {}", status);
        }
        Ok(())
    }
}

fn find_window_id(title_substr: &str) -> Result<String> {
    let output = std::process::Command::new("xdotool")
        .args(["search", "--name", title_substr])
        .output()
        .context("Failed to run xdotool search")?;

    if !output.status.success() {
        anyhow::bail!(
            "xdotool search failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let window_id = stdout
        .lines()
        .next()
        .context("No window found matching title")?
        .trim()
        .to_string();

    if window_id.is_empty() {
        anyhow::bail!("No window found matching \"{}\"", title_substr);
    }

    Ok(window_id)
}
