//! lib.rs — C-ABI & PyO3 Exports for pokered_rust_core
//! Provides `step_vectorized` C-ABI function callable from Python ctypes or C++.

pub mod lr35902;
pub mod vector_env;

use std::sync::Mutex;
use std::sync::OnceLock;
use vector_env::VectorEnvironment;

static GLOBAL_ENV: OnceLock<Mutex<VectorEnvironment>> = OnceLock::new();

fn get_or_init_env(num_envs: usize) -> &'static Mutex<VectorEnvironment> {
    GLOBAL_ENV.get_or_init(|| Mutex::new(VectorEnvironment::new(num_envs)))
}

/// C-ABI exported entrypoint for Python ctypes / C++ zero-copy vectorization.
///
/// # Safety
/// The caller must ensure `actions_ptr` points to at least `batch_size` readable
/// `u8` values, and that `screens_ptr`, `wrams_ptr`, `rewards_ptr`, `dones_ptr`,
/// and `masks_ptr` are valid, writable, non-overlapping buffers sized for
/// `[batch_size, 3, 72, 80]`, `[batch_size, 64]`, `[batch_size]`, `[batch_size]`,
/// and `[batch_size, 8]` respectively.
#[no_mangle]
pub unsafe extern "C" fn step_vectorized(
    actions_ptr: *const u8,
    screens_ptr: *mut u8,
    wrams_ptr: *mut f32,
    rewards_ptr: *mut f32,
    dones_ptr: *mut u8,
    masks_ptr: *mut u8,
    batch_size: i32,
) {
    if actions_ptr.is_null()
        || screens_ptr.is_null()
        || wrams_ptr.is_null()
        || rewards_ptr.is_null()
        || dones_ptr.is_null()
        || masks_ptr.is_null()
        || batch_size <= 0
    {
        return;
    }

    let b = batch_size as usize;
    let env_mutex = get_or_init_env(b);
    let mut env = env_mutex.lock().unwrap();

    let actions = std::slice::from_raw_parts(actions_ptr, b);
    let screens = std::slice::from_raw_parts_mut(screens_ptr, b * 3 * 72 * 80);
    let wrams = std::slice::from_raw_parts_mut(wrams_ptr, b * 64);
    let rewards = std::slice::from_raw_parts_mut(rewards_ptr, b);
    let dones = std::slice::from_raw_parts_mut(dones_ptr, b);
    let masks = std::slice::from_raw_parts_mut(masks_ptr, b * 8);

    env.step_batch(actions, screens, wrams, rewards, dones, masks);
}
