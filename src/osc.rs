//! VRChat OSC UDP client.

use anyhow::Result;
use rosc::{OscMessage, OscPacket, OscType};
use std::net::UdpSocket;

pub struct OscClient {
    socket: UdpSocket,
    target: String,
    is_pressed: bool,
}

impl OscClient {
    /// Create a new OSC client targeting VRChat at localhost:9000.
    pub fn new() -> Result<Self> {
        let socket = UdpSocket::bind("127.0.0.1:0")?;
        Ok(Self {
            socket,
            target: "127.0.0.1:9000".to_string(),
            is_pressed: false,
        })
    }

    /// Send press (UseRight = 1). Automatically sends release first if already pressed.
    pub fn press(&mut self) -> Result<()> {
        if self.is_pressed {
            self.release()?;
        }
        self.send_use_right(1)?;
        self.is_pressed = true;
        tracing::debug!("OSC: Press");
        Ok(())
    }

    /// Send release (UseRight = 0).
    pub fn release(&mut self) -> Result<()> {
        self.send_use_right(0)?;
        self.is_pressed = false;
        tracing::debug!("OSC: Release");
        Ok(())
    }

    /// Click: press then release with a small delay.
    #[allow(dead_code)]
    pub fn click(&mut self) -> Result<()> {
        self.press()?;
        std::thread::sleep(std::time::Duration::from_millis(50));
        self.release()?;
        Ok(())
    }

    /// Check if button is currently pressed.
    pub fn is_pressed(&self) -> bool {
        self.is_pressed
    }

    fn send_use_right(&self, value: i32) -> Result<()> {
        let msg = OscPacket::Message(OscMessage {
            addr: "/input/UseRight".to_string(),
            args: vec![OscType::Int(value)],
        });
        let buf = rosc::encoder::encode(&msg)?;
        self.socket.send_to(&buf, &self.target)?;
        Ok(())
    }
}
