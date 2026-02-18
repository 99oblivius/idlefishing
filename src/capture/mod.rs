pub mod grim;
pub mod pipewire;

use anyhow::Result;
use image::RgbImage;

/// Trait for frame capture backends.
pub trait FrameSource: Send {
    /// Capture the next frame. May block briefly.
    fn next_frame(&mut self) -> Result<RgbImage>;

    /// Signal the capture backend to stop.  Called before dropping to unblock
    /// any pending `next_frame()` call.  Default implementation does nothing.
    #[allow(dead_code)]
    fn signal_shutdown(&mut self) {}
}

/// Create the best available capture backend.
///
/// This is async because PipeWire portal negotiation requires D-Bus.
/// Tries PipeWire first, falls back to grim on failure.
pub async fn create_capture(config: &crate::config::CaptureConfig) -> Result<Box<dyn FrameSource>> {
    match config.backend.as_str() {
        "grim" => {
            tracing::info!("Using grim capture backend");
            Ok(Box::new(grim::GrimCapture::new(config)?))
        }
        _ => {
            tracing::info!("Attempting PipeWire capture backend");
            match pipewire::PipewireCapture::new(config).await {
                Ok(cap) => {
                    tracing::info!("PipeWire capture initialized successfully");
                    Ok(Box::new(cap))
                }
                Err(e) => {
                    tracing::warn!("PipeWire capture failed: {:#}, falling back to grim", e);
                    Ok(Box::new(grim::GrimCapture::new(config)?))
                }
            }
        }
    }
}

/// Create capture synchronously (grim only, for test commands).
#[allow(dead_code)]
pub fn create_capture_sync(config: &crate::config::CaptureConfig) -> Result<Box<dyn FrameSource>> {
    tracing::info!("Using grim capture backend (sync)");
    Ok(Box::new(grim::GrimCapture::new(config)?))
}
