//! PipeWire screen capture via xdg-desktop-portal (ashpd).
//!
//! Uses the screencast portal to negotiate window capture with Hyprland,
//! then connects a PipeWire stream on a dedicated thread to receive frames
//! as SHM buffers (safe on NVIDIA -- no DMA-BUF mmap).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{Context as _, Result};
use image::RgbImage;
use pipewire as pw;
use pw::spa;
use tokio::sync::watch;

use super::FrameSource;
use crate::config::CaptureConfig;

/// PipeWire-based screen capture using the xdg-desktop-portal.
pub struct PipewireCapture {
    frame_rx: watch::Receiver<Option<Arc<RgbImage>>>,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl PipewireCapture {
    /// Create a new PipeWire capture.
    ///
    /// This is async because portal negotiation uses D-Bus.
    /// Must be called from within a Tokio runtime.
    pub async fn new(config: &CaptureConfig) -> Result<Self> {
        let restore_token = if config.restore_token.is_empty() {
            None
        } else {
            Some(config.restore_token.clone())
        };

        let (node_id, pw_fd, new_token) = portal_negotiate(restore_token.as_deref()).await?;

        if let Some(token) = new_token {
            tracing::info!("Portal restore token (save to config): {}", token);
            // TODO: persist token back to config.toml automatically
        }

        let (frame_tx, frame_rx) = watch::channel(None);
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = shutdown.clone();

        let thread = std::thread::Builder::new()
            .name("pipewire-capture".into())
            .spawn(move || {
                if let Err(e) = run_pipewire(pw_fd, node_id, frame_tx, shutdown_clone) {
                    tracing::error!("PipeWire thread exited with error: {:#}", e);
                }
            })
            .context("Failed to spawn PipeWire thread")?;

        Ok(Self {
            frame_rx,
            shutdown,
            thread: Some(thread),
        })
    }
}

impl FrameSource for PipewireCapture {
    fn signal_shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }

    fn next_frame(&mut self) -> Result<RgbImage> {
        // Wait for a *new* frame, checking shutdown periodically.
        loop {
            if self.shutdown.load(Ordering::Relaxed) {
                anyhow::bail!("PipeWire capture shutting down");
            }
            match self.frame_rx.has_changed() {
                Ok(true) => {
                    // A new frame is available — consume it.
                    if let Some(frame) = self.frame_rx.borrow_and_update().as_ref() {
                        return Ok((**frame).clone());
                    }
                    // Value was None (shouldn't happen after first frame), keep waiting.
                }
                Ok(false) => {
                    // No new frame yet — brief sleep to avoid busy-waiting.
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(_) => {
                    anyhow::bail!("PipeWire stream closed");
                }
            }
        }
    }
}

impl Drop for PipewireCapture {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            if let Err(e) = handle.join() {
                tracing::warn!("PipeWire thread panicked on join: {:?}", e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portal negotiation (async D-Bus via ashpd)
// ---------------------------------------------------------------------------

async fn portal_negotiate(
    restore_token: Option<&str>,
) -> Result<(u32, std::os::fd::OwnedFd, Option<String>)> {
    use ashpd::desktop::screencast::{CursorMode, Screencast, SourceType};

    let proxy = Screencast::new().await.context("Failed to create screencast proxy")?;
    let session = proxy.create_session().await.context("Failed to create screencast session")?;

    proxy
        .select_sources(
            &session,
            CursorMode::Hidden,
            SourceType::Window.into(),
            false,
            restore_token,
            ashpd::desktop::PersistMode::ExplicitlyRevoked,
        )
        .await
        .context("Failed to select sources")?;

    let response = proxy
        .start(&session, &ashpd::WindowIdentifier::default())
        .await
        .context("Failed to start screencast")?
        .response()
        .context("Portal response error")?;

    let stream = response
        .streams()
        .first()
        .ok_or_else(|| anyhow::anyhow!("Portal returned no streams"))?;

    let node_id = stream.pipe_wire_node_id();
    let token = response.restore_token().map(|s| s.to_owned());
    let fd = proxy
        .open_pipe_wire_remote(&session)
        .await
        .context("Failed to open PipeWire remote")?;

    tracing::info!(node_id, "Portal negotiation complete");
    Ok((node_id, fd, token))
}

// ---------------------------------------------------------------------------
// PipeWire stream thread
// ---------------------------------------------------------------------------

/// Negotiated video format info, set in param_changed callback.
struct StreamState {
    format: Option<NegotiatedFormat>,
    frame_tx: watch::Sender<Option<Arc<RgbImage>>>,
}

#[derive(Debug, Clone, Copy)]
struct NegotiatedFormat {
    width: u32,
    height: u32,
    stride: u32,
    format: spa::param::video::VideoFormat,
}

fn run_pipewire(
    pw_fd: std::os::fd::OwnedFd,
    node_id: u32,
    frame_tx: watch::Sender<Option<Arc<RgbImage>>>,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    pw::init();

    let mainloop = pw::main_loop::MainLoop::new(None)
        .context("Failed to create PipeWire MainLoop")?;
    let context = pw::context::Context::new(&mainloop)
        .context("Failed to create PipeWire Context")?;
    let core = context
        .connect_fd(pw_fd, None)
        .context("Failed to connect to PipeWire remote via fd")?;

    let stream = pw::stream::Stream::new(
        &core,
        "idlefishing-capture",
        pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
        },
    )
    .context("Failed to create PipeWire stream")?;

    let _listener = stream
        .add_local_listener_with_user_data(StreamState {
            format: None,
            frame_tx,
        })
        .state_changed({
            let ml = mainloop.downgrade();
            move |_, _, old, new| {
                tracing::debug!(?old, ?new, "PipeWire stream state changed");
                if let pw::stream::StreamState::Error(ref e) = new {
                    tracing::error!(error = %e, "PipeWire stream error");
                    if let Some(ml) = ml.upgrade() {
                        ml.quit();
                    }
                }
            }
        })
        .param_changed(|_stream, user_data, id, param| {
            let Some(param) = param else { return };
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }

            let (media_type, media_subtype) =
                match spa::param::format_utils::parse_format(param) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::warn!("Failed to parse format: {:?}", e);
                        return;
                    }
                };

            if media_type != spa::param::format::MediaType::Video
                || media_subtype != spa::param::format::MediaSubtype::Raw
            {
                return;
            }

            let mut info = spa::param::video::VideoInfoRaw::new();
            if info.parse(param).is_err() {
                tracing::warn!("Failed to parse video info raw");
                return;
            }

            let size = info.size();
            let fmt = info.format();
            let framerate = info.framerate();

            // Compute stride from format and width
            let bpp: u32 = match fmt {
                spa::param::video::VideoFormat::BGRx
                | spa::param::video::VideoFormat::BGRA
                | spa::param::video::VideoFormat::RGBx
                | spa::param::video::VideoFormat::RGBA => 4,
                spa::param::video::VideoFormat::RGB
                | spa::param::video::VideoFormat::BGR => 3,
                _ => 4, // assume 4 for unknown
            };
            let stride = size.width * bpp;

            tracing::info!(
                format = ?fmt,
                width = size.width,
                height = size.height,
                fps_num = framerate.num,
                fps_denom = framerate.denom,
                stride,
                "Negotiated video format"
            );

            user_data.format = Some(NegotiatedFormat {
                width: size.width,
                height: size.height,
                stride,
                format: fmt,
            });
        })
        .process({
            let shutdown = shutdown.clone();
            let ml = mainloop.downgrade();
            move |stream_ref, user_data| {
                if shutdown.load(Ordering::Relaxed) {
                    if let Some(ml) = ml.upgrade() {
                        ml.quit();
                    }
                    return;
                }

                let Some(fmt) = user_data.format else {
                    return;
                };

                let Some(mut buffer) = stream_ref.dequeue_buffer() else {
                    return;
                };

                let datas = buffer.datas_mut();
                if datas.is_empty() {
                    return;
                }

                let data = &mut datas[0];

                // Extract chunk info first to avoid borrow conflicts
                let chunk_offset;
                let chunk_size;
                {
                    let chunk = data.chunk();
                    chunk_size = chunk.size() as usize;
                    chunk_offset = chunk.offset() as usize;
                }

                if chunk_size == 0 {
                    return;
                }

                let Some(pixel_data) = data.data() else {
                    tracing::warn!("Got unmappable buffer (DMA-BUF?), skipping frame");
                    return;
                };

                if chunk_offset + chunk_size > pixel_data.len() {
                    tracing::warn!("Buffer chunk exceeds data bounds");
                    return;
                }
                let pixel_data = &pixel_data[chunk_offset..chunk_offset + chunk_size];

                let rgb = buffer_to_rgb(pixel_data, fmt.format, fmt.width, fmt.height, fmt.stride);
                let _ = user_data.frame_tx.send(Some(Arc::new(rgb)));

                // buffer is dropped here, which returns it to PipeWire
            }
        })
        .register()
        .context("Failed to register PipeWire stream listener")?;

    // Build format negotiation parameters
    let params_bytes = build_format_params();
    let mut params = [spa::pod::Pod::from_bytes(&params_bytes)
        .context("Failed to create Pod from format params")?];

    stream
        .connect(
            spa::utils::Direction::Input,
            Some(node_id),
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut params,
        )
        .context("Failed to connect PipeWire stream")?;

    tracing::info!("PipeWire mainloop starting");
    mainloop.run();
    tracing::info!("PipeWire mainloop exited");

    Ok(())
}

// ---------------------------------------------------------------------------
// Format negotiation
// ---------------------------------------------------------------------------

fn build_format_params() -> Vec<u8> {
    use spa::pod::{self, serialize::PodSerializer};

    let obj = pod::object!(
        spa::utils::SpaTypes::ObjectParamFormat,
        spa::param::ParamType::EnumFormat,
        pod::property!(
            spa::param::format::FormatProperties::MediaType,
            Id,
            spa::param::format::MediaType::Video
        ),
        pod::property!(
            spa::param::format::FormatProperties::MediaSubtype,
            Id,
            spa::param::format::MediaSubtype::Raw
        ),
        pod::property!(
            spa::param::format::FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            spa::param::video::VideoFormat::BGRx,
            spa::param::video::VideoFormat::BGRx,
            spa::param::video::VideoFormat::BGRA,
            spa::param::video::VideoFormat::RGBx,
            spa::param::video::VideoFormat::RGBA,
            spa::param::video::VideoFormat::RGB
        ),
        pod::property!(
            spa::param::format::FormatProperties::VideoSize,
            Choice,
            Range,
            Rectangle,
            spa::utils::Rectangle { width: 1920, height: 1080 },
            spa::utils::Rectangle { width: 1, height: 1 },
            spa::utils::Rectangle { width: 4096, height: 4096 }
        ),
        pod::property!(
            spa::param::format::FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            spa::utils::Fraction { num: 30, denom: 1 },
            spa::utils::Fraction { num: 0, denom: 1 },
            spa::utils::Fraction { num: 144, denom: 1 }
        )
    );

    PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    // SAFETY: static struct — serialization failure is a build bug
    .expect("Failed to serialize format params")
    .0
    .into_inner()
}

// ---------------------------------------------------------------------------
// Pixel format conversion
// ---------------------------------------------------------------------------

fn buffer_to_rgb(
    pixel_data: &[u8],
    format: spa::param::video::VideoFormat,
    width: u32,
    height: u32,
    stride: u32,
) -> RgbImage {
    let stride = stride as usize;
    let w = width as usize;
    let h = height as usize;
    let mut rgb_buf = vec![0u8; w * h * 3];

    for y in 0..h {
        let src_row = &pixel_data[y * stride..];
        let dst_off = y * w * 3;

        match format {
            spa::param::video::VideoFormat::BGRx | spa::param::video::VideoFormat::BGRA => {
                for x in 0..w {
                    let si = x * 4;
                    let di = dst_off + x * 3;
                    rgb_buf[di] = src_row[si + 2];     // R
                    rgb_buf[di + 1] = src_row[si + 1]; // G
                    rgb_buf[di + 2] = src_row[si];     // B
                }
            }
            spa::param::video::VideoFormat::RGBx | spa::param::video::VideoFormat::RGBA => {
                for x in 0..w {
                    let si = x * 4;
                    let di = dst_off + x * 3;
                    rgb_buf[di] = src_row[si];
                    rgb_buf[di + 1] = src_row[si + 1];
                    rgb_buf[di + 2] = src_row[si + 2];
                }
            }
            spa::param::video::VideoFormat::RGB => {
                rgb_buf[dst_off..dst_off + w * 3].copy_from_slice(&src_row[..w * 3]);
            }
            spa::param::video::VideoFormat::BGR => {
                for x in 0..w {
                    let si = x * 3;
                    let di = dst_off + x * 3;
                    rgb_buf[di] = src_row[si + 2];
                    rgb_buf[di + 1] = src_row[si + 1];
                    rgb_buf[di + 2] = src_row[si];
                }
            }
            _ => {
                tracing::warn!(?format, "Unhandled video format, filling black");
            }
        }
    }

    // SAFETY: rgb_buf is computed as w*h*3 on lines above — size always matches
    RgbImage::from_raw(width, height, rgb_buf).expect("Buffer size mismatch in RGB conversion")
}
