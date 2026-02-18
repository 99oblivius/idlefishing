use anyhow::{Context, Result};
use image::RgbImage;
use std::process::Command;

use super::FrameSource;
use crate::config::CaptureConfig;

pub struct GrimCapture {
    output_name: Option<String>,
}

impl GrimCapture {
    pub fn new(config: &CaptureConfig) -> Result<Self> {
        // Verify grim is available
        let status = Command::new("which").arg("grim").output()
            .context("Failed to check for grim")?;
        if !status.status.success() {
            anyhow::bail!("grim is not installed. Install it for screen capture on Wayland.");
        }
        let output_name = if config.grim_output.is_empty() {
            None
        } else {
            Some(config.grim_output.clone())
        };
        Ok(Self { output_name })
    }
}

impl FrameSource for GrimCapture {
    fn next_frame(&mut self) -> Result<RgbImage> {
        let mut cmd = Command::new("grim");
        cmd.arg("-t").arg("ppm");
        if let Some(ref output) = self.output_name {
            cmd.arg("-o").arg(output);
        }
        cmd.arg("-"); // output to stdout

        let output = cmd.output().context("Failed to run grim")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("grim failed: {}", stderr);
        }

        let img = image::load_from_memory_with_format(&output.stdout, image::ImageFormat::Pnm)
            .context("Failed to parse PPM output from grim")?;

        Ok(img.to_rgb8())
    }
}
