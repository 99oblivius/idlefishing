//! Thread-safe circular replay buffer for storing transitions.
//!
//! Uses a `VecDeque` as the backing store with a fixed capacity. When full,
//! the oldest transitions are evicted. Sampling uses evenly-spaced indices
//! to avoid adding a `rand` dependency.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// A single state-action-reward-next_state transition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transition {
    /// Flattened state vector (7 elements).
    pub state: [f32; 7],
    /// Action taken: 0 = Release, 1 = Press.
    pub action: u8,
    /// Scalar reward for this transition.
    pub reward: f32,
    /// Flattened next-state vector (7 elements).
    pub next_state: [f32; 7],
    /// Whether this transition was recorded during a human override.
    pub is_human_override: bool,
    /// Timestamp in milliseconds since some epoch.
    pub timestamp_ms: u64,
}

/// Circular replay buffer with fixed capacity.
pub struct ReplayBuffer {
    buffer: VecDeque<Transition>,
    capacity: usize,
    /// Simple PRNG state for sampling (xorshift32).
    rng_state: u32,
}

impl ReplayBuffer {
    /// Create a new empty replay buffer with the given capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: VecDeque::with_capacity(capacity.min(1024)),
            capacity,
            // Seed with a non-zero value; the exact seed is not critical.
            rng_state: 0xDEAD_BEEF,
        }
    }

    /// Push a transition, evicting the oldest if at capacity.
    pub fn push(&mut self, transition: Transition) {
        if self.buffer.len() >= self.capacity {
            self.buffer.pop_front();
        }
        self.buffer.push_back(transition);
    }

    /// Sample a batch of transitions.
    ///
    /// Uses a simple xorshift32 PRNG to pick random indices from the buffer.
    /// If `batch_size` exceeds the buffer length, returns all transitions.
    pub fn sample_batch(&mut self, batch_size: usize) -> Vec<Transition> {
        let len = self.buffer.len();
        if len == 0 {
            return Vec::new();
        }
        if batch_size >= len {
            return self.buffer.iter().cloned().collect();
        }

        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let idx = self.next_random() as usize % len;
            batch.push(self.buffer[idx].clone());
        }
        batch
    }

    /// Number of transitions currently stored.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Serialize the buffer contents to disk using bincode.
    pub fn save_to_disk(&self, path: &str) -> anyhow::Result<()> {
        let data: Vec<Transition> = self.buffer.iter().cloned().collect();
        let encoded = bincode::serialize(&data)?;
        std::fs::write(path, encoded)?;
        Ok(())
    }

    /// Deserialize a replay buffer from a bincode file on disk.
    pub fn load_from_disk(path: &str) -> anyhow::Result<Self> {
        let bytes = std::fs::read(path)?;
        let data: Vec<Transition> = bincode::deserialize(&bytes)?;
        let capacity = data.len().max(1024);
        let mut buffer = VecDeque::with_capacity(capacity);
        for t in data {
            buffer.push_back(t);
        }
        Ok(Self {
            buffer,
            capacity,
            rng_state: 0xDEAD_BEEF,
        })
    }

    /// Simple xorshift32 PRNG. Returns a pseudo-random u32.
    fn next_random(&mut self) -> u32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        x
    }
}

/// Thread-safe wrapper around `ReplayBuffer`.
pub type SharedReplayBuffer = Arc<Mutex<ReplayBuffer>>;

/// Create a new thread-safe replay buffer with the given capacity.
pub fn new_shared_buffer(capacity: usize) -> SharedReplayBuffer {
    Arc::new(Mutex::new(ReplayBuffer::new(capacity)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_transition(action: u8, reward: f32) -> Transition {
        Transition {
            state: [0.0; 7],
            action,
            reward,
            next_state: [0.0; 7],
            is_human_override: false,
            timestamp_ms: 0,
        }
    }

    #[test]
    fn test_push_and_len() {
        let mut buf = ReplayBuffer::new(10);
        assert!(buf.is_empty());
        buf.push(make_transition(0, 1.0));
        assert_eq!(buf.len(), 1);
    }

    #[test]
    fn test_capacity_eviction() {
        let mut buf = ReplayBuffer::new(3);
        for i in 0..5 {
            buf.push(make_transition(0, i as f32));
        }
        assert_eq!(buf.len(), 3);
        // Oldest transitions (rewards 0.0, 1.0) should be evicted.
        assert_eq!(buf.buffer[0].reward, 2.0);
        assert_eq!(buf.buffer[1].reward, 3.0);
        assert_eq!(buf.buffer[2].reward, 4.0);
    }

    #[test]
    fn test_sample_batch_returns_correct_size() {
        let mut buf = ReplayBuffer::new(100);
        for i in 0..50 {
            buf.push(make_transition(0, i as f32));
        }
        let batch = buf.sample_batch(10);
        assert_eq!(batch.len(), 10);
    }

    #[test]
    fn test_sample_batch_larger_than_buffer() {
        let mut buf = ReplayBuffer::new(100);
        for i in 0..5 {
            buf.push(make_transition(0, i as f32));
        }
        let batch = buf.sample_batch(20);
        assert_eq!(batch.len(), 5);
    }

    #[test]
    fn test_sample_empty_buffer() {
        let mut buf = ReplayBuffer::new(100);
        let batch = buf.sample_batch(10);
        assert!(batch.is_empty());
    }

    #[test]
    fn test_save_and_load() {
        let dir = std::env::temp_dir();
        let path = dir.join("test_replay_buffer.bin");
        let path_str = path.to_str().unwrap();

        let mut buf = ReplayBuffer::new(100);
        for i in 0..10 {
            buf.push(make_transition(i % 2, i as f32));
        }
        buf.save_to_disk(path_str).unwrap();

        let loaded = ReplayBuffer::load_from_disk(path_str).unwrap();
        assert_eq!(loaded.len(), 10);
        assert_eq!(loaded.buffer[0].reward, 0.0);
        assert_eq!(loaded.buffer[9].reward, 9.0);

        // Cleanup
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_shared_buffer() {
        let shared = new_shared_buffer(100);
        {
            let mut buf = shared.lock().unwrap();
            buf.push(make_transition(1, 42.0));
        }
        let buf = shared.lock().unwrap();
        assert_eq!(buf.len(), 1);
    }
}
