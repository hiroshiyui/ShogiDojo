//! The inner loops of the evaluation.
//!
//! Processors have special instructions that calculate 8 to 32 small numbers
//! at once (SIMD). Each processor family has its own, so we choose the best
//! available version when the network is loaded:
//!
//! - `Avx2`: PCs since about 2013
//! - `Dot`: most phones since about 2018 (one instruction does 16
//!   multiplications and additions)
//! - `Neon`: every 64-bit ARM phone
//! - `Plain`: ordinary Rust, for everything else; also the readable version
//!
//! The tests check that all versions give identical results.
//!
//! ## Why this is safe
//!
//! There are two kinds of `unsafe` here:
//!
//! 1. Calling a function that needs certain instructions. This is only done
//!    for a [`Backend`] whose `is_available` was checked: `Network` holds only
//!    such backends.
//! 2. Loading and storing through pointers. The pointers always come from an
//!    array of the right length.

use super::network::WIDTH;

type Sum = [i16; WIDTH];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Plain,
    Avx2,
    Neon,
    Dot,
}

impl Backend {
    pub const ALL: [Backend; 4] = [Backend::Plain, Backend::Avx2, Backend::Neon, Backend::Dot];

    pub fn is_available(self) -> bool {
        match self {
            Backend::Plain => true,
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => true, // part of every 64-bit ARM processor
            #[cfg(target_arch = "aarch64")]
            Backend::Dot => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[allow(unreachable_patterns)] // depends on the processor
            _ => false,
        }
    }

    pub fn best() -> Backend {
        [Backend::Avx2, Backend::Dot, Backend::Neon]
            .into_iter()
            .find(|backend| backend.is_available())
            .unwrap_or(Backend::Plain)
    }

    /// `sum += row`
    #[inline]
    pub fn add(self, sum: &mut Sum, row: &Sum) {
        for (s, &r) in sum.iter_mut().zip(row) {
            *s = s.wrapping_add(r);
        }
    }

    /// `new = old + added - removed`
    #[inline]
    pub fn update(self, new: &mut Sum, old: &Sum, added: &Sum, removed: &Sum) {
        #[cfg(target_arch = "x86_64")]
        if self == Backend::Avx2 {
            // SAFETY: AVX2 is available (point 1 above).
            return unsafe { avx2::update(new, old, added, removed) };
        }
        update_plain(new, old, added, removed);
    }

    /// `new = old + both added - both removed`
    #[inline]
    pub fn update_two(self, new: &mut Sum, old: &Sum, added: [&Sum; 2], removed: [&Sum; 2]) {
        #[cfg(target_arch = "x86_64")]
        if self == Backend::Avx2 {
            // SAFETY: AVX2 is available (point 1 above).
            return unsafe { avx2::update_two(new, old, added, removed) };
        }
        update_two_plain(new, old, added, removed);
    }

    /// `sums[o] += input[i] * weight(o, i)` for all inputs and 32 outputs.
    ///
    /// Inputs are taken in groups of four. Most activations are 0, and a group
    /// of four zeros is skipped. `weights` has 32 x 4 numbers per group.
    #[inline]
    pub fn add_products(self, sums: &mut [i32; 32], input: &[i8], weights: &[i8]) {
        assert_eq!(weights.len(), input.len() * 32);
        match self {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: AVX2 is available (point 1 above).
            Backend::Avx2 => unsafe { avx2::add_products(sums, input, weights) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: the dot product is available (point 1 above).
            Backend::Dot => unsafe { arm::add_products_dot(sums, input, weights) },
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => arm::add_products_neon(sums, input, weights),
            _ => add_products_plain(sums, input, weights),
        }
    }
}

// The compiler turns these simple loops into SIMD instructions by itself: on
// ARM the best ones, on a PC older ones unless AVX2 is switched on (below).

#[inline(always)]
fn update_plain(new: &mut Sum, old: &Sum, added: &Sum, removed: &Sum) {
    for i in 0..WIDTH {
        new[i] = old[i].wrapping_add(added[i]).wrapping_sub(removed[i]);
    }
}

#[inline(always)]
fn update_two_plain(new: &mut Sum, old: &Sum, added: [&Sum; 2], removed: [&Sum; 2]) {
    for i in 0..WIDTH {
        new[i] = old[i]
            .wrapping_add(added[0][i])
            .wrapping_add(added[1][i])
            .wrapping_sub(removed[0][i])
            .wrapping_sub(removed[1][i]);
    }
}

fn add_products_plain(sums: &mut [i32; 32], input: &[i8], weights: &[i8]) {
    for (group, weights) in input.as_chunks::<4>().0.iter().zip(weights.as_chunks::<128>().0.iter())
    {
        if *group == [0; 4] {
            continue;
        }
        for (sum, weights) in sums.iter_mut().zip(weights.as_chunks::<4>().0.iter()) {
            for (&x, &w) in group.iter().zip(weights) {
                *sum += x as i32 * w as i32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Sum, update_plain, update_two_plain};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub fn update(new: &mut Sum, old: &Sum, added: &Sum, removed: &Sum) {
        update_plain(new, old, added, removed);
    }

    #[target_feature(enable = "avx2")]
    pub fn update_two(new: &mut Sum, old: &Sum, added: [&Sum; 2], removed: [&Sum; 2]) {
        update_two_plain(new, old, added, removed);
    }

    #[target_feature(enable = "avx2")]
    pub fn add_products(sums: &mut [i32; 32], input: &[i8], weights: &[i8]) {
        let ones = _mm256_set1_epi16(1);
        let mut totals = [_mm256_setzero_si256(); 4];
        for (group, weights) in
            input.as_chunks::<4>().0.iter().zip(weights.as_chunks::<128>().0.iter())
        {
            let group = i32::from_le_bytes(group.map(|x| x as u8));
            if group == 0 {
                continue;
            }
            let group = _mm256_set1_epi32(group);
            for (total, weights) in totals.iter_mut().zip(weights.as_chunks::<32>().0.iter()) {
                // SAFETY: the array has exactly 32 bytes.
                let weights = unsafe { _mm256_loadu_si256(weights.as_ptr().cast()) };
                // Two products of at most 127 * 127 fit into 16 bits.
                let pairs = _mm256_maddubs_epi16(group, weights);
                *total = _mm256_add_epi32(*total, _mm256_madd_epi16(pairs, ones));
            }
        }
        for (sums, total) in sums.as_chunks_mut::<8>().0.iter_mut().zip(totals) {
            // SAFETY: the array has exactly 8 numbers of 4 bytes.
            unsafe {
                let sum = _mm256_loadu_si256(sums.as_ptr().cast());
                _mm256_storeu_si256(sums.as_mut_ptr().cast(), _mm256_add_epi32(sum, total));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    /// Everything around the central calculation is the same for both versions.
    macro_rules! add_products {
        ($sums:ident, $input:ident, $weights:ident, $step:expr) => {
            // SAFETY: `as_chunks` makes each array exactly as long as the
            // loads and stores need: 16 weights, or 4 sums. NEON is part of
            // every 64-bit ARM processor.
            unsafe {
                let mut totals = [vdupq_n_s32(0); 8];
                for (group, weights) in
                    $input.as_chunks::<4>().0.iter().zip($weights.as_chunks::<128>().0.iter())
                {
                    let group = i32::from_le_bytes(group.map(|x| x as u8));
                    if group == 0 {
                        continue;
                    }
                    let group = vreinterpretq_s8_s32(vdupq_n_s32(group));
                    for (total, weights) in
                        totals.iter_mut().zip(weights.as_chunks::<16>().0.iter())
                    {
                        *total = $step(*total, group, vld1q_s8(weights.as_ptr()));
                    }
                }
                for (sums, total) in $sums.as_chunks_mut::<4>().0.iter_mut().zip(totals) {
                    vst1q_s32(sums.as_mut_ptr(), vaddq_s32(vld1q_s32(sums.as_ptr()), total));
                }
            }
        };
    }

    #[target_feature(enable = "dotprod")]
    pub fn add_products_dot(sums: &mut [i32; 32], input: &[i8], weights: &[i8]) {
        add_products!(sums, input, weights, |total, x, w| vdotq_s32(total, x, w));
    }

    pub fn add_products_neon(sums: &mut [i32; 32], input: &[i8], weights: &[i8]) {
        add_products!(sums, input, weights, |total, x, w| {
            let low = vmull_s8(vget_low_s8(x), vget_low_s8(w));
            let high = vmull_high_s8(x, w);
            // Two products of at most 127 * 127 fit into 16 bits.
            vpadalq_s16(total, vpaddq_s16(low, high))
        });
    }
}
