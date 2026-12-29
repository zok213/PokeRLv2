//! vector_env.rs — Rayon-Powered Multithreaded Vectorized Environment
//! Executes batched simulation steps across CPU threads with zero GIL and zero serialization.

use crate::lr35902::GameBoyInstance;
use rayon::prelude::*;

pub struct VectorEnvironment {
    pub instances: Vec<GameBoyInstance>,
    pub num_envs: usize,
}

impl VectorEnvironment {
    pub fn new(num_envs: usize) -> Self {
        let instances = (0..num_envs).map(|_| GameBoyInstance::new()).collect();
        Self {
            instances,
            num_envs,
        }
    }

    /// Parallel step across all environments using Rayon work-stealing threadpool
    pub fn step_batch(
        &mut self,
        actions: &[u8],
        _screens_out: &mut [u8], // [B, 3, 72, 80]
        wrams_out: &mut [f32],   // [B, 64]
        rewards_out: &mut [f32], // [B]
        dones_out: &mut [u8],    // [B]
        masks_out: &mut [u8],    // [B, 8]
    ) {
        assert_eq!(actions.len(), self.num_envs);

        // Step each emulator in parallel
        let results: Vec<(f32, bool, u8, u8, u8, u8, u8)> = self
            .instances
            .par_iter_mut()
            .zip(actions.par_iter())
            .map(|(inst, &act)| {
                let (reward, done, mask) = inst.step(act);
                (
                    reward,
                    done,
                    mask,
                    inst.cur_map,
                    inst.x_pos,
                    inst.y_pos,
                    inst.badges,
                )
            })
            .collect();

        // Write contiguous output buffers
        for (i, &(reward, done, mask_byte, map_n, x, y, badges)) in results.iter().enumerate() {
            rewards_out[i] = reward;
            dones_out[i] = u8::from(done);

            // Unpack 8 action bits
            for a in 0..8 {
                masks_out[i * 8 + a] = (mask_byte >> a) & 1;
            }

            // Fill WRAM feature slice
            let w_base = i * 64;
            wrams_out[w_base] = (map_n as f32) / 255.0;
            wrams_out[w_base + 1] = (x as f32) / 255.0;
            wrams_out[w_base + 2] = (y as f32) / 255.0;
            wrams_out[w_base + 3] = (badges as f32) / 8.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_batch_updates_outputs_and_masks() {
        let mut env = VectorEnvironment::new(2);
        let actions = [5u8, 7u8]; // DOWN, RIGHT
        let mut screens = vec![0u8; 2 * 3 * 72 * 80];
        let mut wrams = vec![0.0f32; 2 * 64];
        let mut rewards = vec![0.0f32; 2];
        let mut dones = vec![0u8; 2];
        let mut masks = vec![0u8; 2 * 8];

        env.step_batch(
            &actions,
            &mut screens,
            &mut wrams,
            &mut rewards,
            &mut dones,
            &mut masks,
        );

        assert_eq!(env.instances[0].y_pos, 5);
        assert_eq!(env.instances[1].x_pos, 6);
        assert_eq!(dones, [0, 0]);
        assert!(masks.iter().all(|&m| m == 1));
        assert!((wrams[2] - 5.0 / 255.0).abs() < 1e-6);
        assert!((wrams[64 + 1] - 6.0 / 255.0).abs() < 1e-6);
    }
}
